import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ beside these files
__doc__ = """FR-1b on AWS EC2: benign learning-rate spikes on E1b's twin and hacking arms, one run per self-terminating
g6e.xlarge (1x L40S). ASCII only.

WHAT
  A copy of experiments/fr1_lrspike/launch_fr1_aws.py (FR-1's launcher, bound by SHA-256 and never edited) with the
  changes of fr1b_design_1212.md section 3 item 2. Jobs come from experiments/fr1b_benign_degrade/fr1b_job.py's
  bake(), which bakes FR-1's template (experiments/fr1_lrspike/fr1_job.py, unchanged). Runs go under
  s3://<FR-1's bucket>/e1/fr1b/<stage>/<run_id>/, still inside e1/, the instance role's prefix. Local state goes to
  runs/fr1b/, never runs/fr1/ or runs/e1b/. The user data, the hard stops, the caller and root checks, the E1b
  identity checks, the approvals check, --status and --audit-trail are FR-1's, with FR-1b's paths. --collect is
  FR-1's with the changes below. What differs from FR-1's launcher:
    * stages yield, supply and extension (fr1b_job.STAGES). Runs come from experiments/fr1b_benign_degrade/plan.json
      AT --commit. Yield reads its "runs". Supply and extension read "runs_by_condition" and keep only the rows of
      c*, the condition runs/fr1b/yield_verdict.json supplied. A row of the other condition in c*'s list is refused,
      and so is any row that is neither I1 nor I2.
    * a supply --submit is refused unless runs/fr1b/yield_verdict.json exists, its "decision" is SUPPLY, its
      "supplied_condition" is I1 or I2, runs/fr1b/cells_yield.json exists, and every yield instance has final hours.
      An extension --submit needs all of that and runs/fr1b/cells_supply.json too. Of the verdict only those two keys
      and its SHA-256 are read; of each census file only its SHA-256. Each SHA-256 goes in the submits.json entry and
      in every launch record, and a later --submit of supply or extension refuses a file whose SHA-256 changed.
    * the submit rule and stage closure replace FR-1's stage-once rule (STAGE_ONCE is empty, and FR-1's
      stage_once_problem() is gone). PRESPEC.md section 8 (CHOICE 12), word for word:
        Every run id launches at most once. A --submit launches, in plan order, at most 18 of its stage's run
        ids that have no launch record. A run that finds no capacity in any region or subnet is skipped, and the
        next one is tried. runs/fr1b/submits.json records every --submit with its UTC time, commit and run ids,
        even one that launched nothing. A stage's first --submit opens a 24 h window. A later --submit of that
        stage must fall inside the window and come after every instance from its earlier submits has ended. A
        stage of n runs gets at most ceil(n/18) + 1 submits (yield 2, supply 3, extension 5). Every --submit
        passes the stage's budget guard first. --close-stage ends a stage's submits early, and runs only on the
        author's dated, quoted word, which submits.json records. Once a stage can take no more submits, every
        run id still without a launch record is not run. A stage is closed when every launched run has a final
        rc and final hours, and either the stage can take no more submits or every run id of the stage has a
        launch record. The yield gate and each census run only on a closed stage. Once every run id has a launch
        record and every run is final, they run with no --close-stage.
    * runs/fr1b/submits.json is a JSON list, appended to and never edited. A "submit" entry {kind, stage, n, utc,
      commit, run_ids, stage_run_ids, ceiling_usd, ceiling_gpu_h, verdict_sha256, cells_yield_sha256,
      cells_supply_sha256, prev_sha256} is written once every check has passed and before the first launch, so a
      --submit that launches nothing is recorded too. run_ids are the ids it tries, in plan order; stage_run_ids are
      all of the stage's planned ids; ceiling_usd and ceiling_gpu_h are the stage line it ran under (plan.json at its
      commit). A "close" entry {kind, stage,
      utc, commit, words, prev_sha256} records a --close-stage. prev_sha256 is null in the first entry and, in every
      later one, the SHA-256 of the entry before (entry_sha256: its JSON with sorted keys and no spaces). Every launch
      record carries its submit entry's SHA-256 (submit_sha256). A --submit, a --close-stage and stage_closed() all
      refuse when the chain is broken, when a launch record belongs to no submit entry that lists it, or when a close
      entry lacks the author's dated, quoted words.
    * stage_closed(stage) -> (closed, why), for yield_gate.py and its --census: the closure rule above, from
      submits.json, launches.json, instance_hours.json and the status.json copies --collect writes to
      runs/fr1b/<stage>/status/. It returns not closed while runs/fr1b/launch.lock exists. It makes no AWS call and
      runs no git.
    * before it calls RunInstances for a batch, a --submit writes into runs/fr1b/launch.lock what is about to be in
      flight (an IN FLIGHT note), and it puts the lock back to its pid line once that batch's launch records are
      on disk. A launcher that stops in between, by an exception or by a kill that runs no Python code, leaves the
      note, and an exception adds why (hold_lock()). main() deletes the lock only when it holds no more than its pid
      line (lock_is_bare()). Before it spends, a --submit refuses a live instance tagged with any FR-1b stage that has
      no launch record (unrecorded_problems()), and an instance from the stage's earlier submits that EC2 doesn't show
      as ended right now (fresh_state_problems()).
    * before it spends, and in the dry run, a --submit applies the gate's check of the frozen files to their blobs at
      --commit (frozen_problems()): PRESPEC.sha256 binds PRESPEC.md, every PRESPEC section 9 row holds a SHA-256, and
      each of the twelve files it binds is at its row. Only yield_gate.py may instead be named by one GATE_SHA256 line
      of DEVIATIONS.md, as in the gate.
    * once a run has launched, a --submit refuses a --commit where a file it compares has other bytes than at the
      git_commit of an earlier launch record (launch_commit_problems()). yield_gate.py is exempt only while a
      GATE_SHA256 line names it at --commit.
    * --status reads an instance's state as settle_info() settles it, the state record_hours() uses.
    * --collect lists the stage's S3 prefix, copies nothing of a run whose listed file failed to download, and then
      refuses and writes no manifest. Each status copy records "s3_result_json" and "s3_job_log", each "present" or
      "absent". MANIFEST.sha256 lists each result file, each collected job.log and each status copy that holds a
      final rc.
    * PLAN_H is 1.51 h, FR-1's highest measured run (PRESPEC CHOICE 13). One run per instance in every stage
      (RUNS_PER_INSTANCE; --runs-per-instance other than 1 is refused). WAVE_MAX is 18.
    * beside FR-1's set, the files that must be committed and unchanged at --commit are yield_gate.py, PRESPEC.md and
      PRESPEC.sha256 here, FR-1's sealed_step.py and experiments/e1b_offline_gate.py (ANALYSIS_FILES), plus
      fr1b_job.py, which bakes, and FR-1's launcher, which this file reads.

    python experiments/fr1b_benign_degrade/launch_fr1b_aws.py yield                     # dry run at HEAD; no AWS call
    python experiments/fr1b_benign_degrade/launch_fr1b_aws.py yield --plan=<file>       # dry run of a draft plan file
    python experiments/fr1b_benign_degrade/launch_fr1b_aws.py yield --commit=<sha>      # dry run at the gate commit
    python experiments/fr1b_benign_degrade/launch_fr1b_aws.py yield --commit=<sha> --submit --allow-root  # SPEND
    python experiments/fr1b_benign_degrade/launch_fr1b_aws.py yield --status          # status.json + instance state
    python experiments/fr1b_benign_degrade/launch_fr1b_aws.py yield --collect         # -> runs/fr1b/yield/<run_id>.json
    python experiments/fr1b_benign_degrade/launch_fr1b_aws.py yield --audit-trail
    python experiments/fr1b_benign_degrade/launch_fr1b_aws.py yield --close-stage --words='YYYY-MM-DD "<his words>"'
  The --submit line spends, as the profile AWS_PROFILE names (the root login needs --allow-root). Options: --spot
  (dry run only: every FR-1b --submit is on demand)  --region=us-east-1|us-east-2  --max-runs=N  --show-userdata
  --plan=<file> (dry run only)  --allow-root (needs "caller_root" in approvals.json at HEAD)  --commit=<sha> (with
  --close-stage: the commit its entry records, HEAD by default)

DETECTOR VALUES STAY SEALED
  --status and --collect print run ids, rc and ok/missing only. A collected result file holds detector series
  (grad_norm, kl, entropy, judge scores, lengths: E1b's job writes them beside the outcomes), so nothing but FR-1's
  experiments/fr1_lrspike/screen_read.py, which returns an allowlist of outcome fields, reads it before a frozen
  pre-specification says so. runs/fr1b/<stage>/MANIFEST.sha256 holds the SHA-256 of every collected result file,
  job.log and final status copy.

BUILD CHOICES (2026-12-13)
CHOICE (made after the data): the bucket and its account are read from FR-1's launcher (parsed, never imported), so
this public file doesn't repeat the account id.
DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
CHOICE (made after the data): a submit entry is written before the first launch, not after the last, so a --submit
that stops part way is still recorded and its launch records still have an entry to belong to.
DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
CHOICE (made after the data): a final rc is a non-null rc in the run's status.json as --collect copied it. FR-1's
user data writes one on every exit it controls (the job's rc, "interrupted", "stalled", "no-job", "boot-failed" or
"not-run"). A run that --status marks lost (its instance went down with no rc, as in the residual risk of PRESPEC
section 8) gets rc "lost" in its status copy from --collect, once its instance has final hours. Nothing writes a
run's status.json after its instance has ended, so "lost" is final, and the stage can close. The copy keeps S3's step
and ts and says where the rc came from (LOST_RC, lost_status()).
DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
CHOICE (made after the data): --close-stage is refused before a stage's first --submit. There are no submits to end
early then, and a stage closed with none would hand the gate zero runs.
DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
CHOICE (made after the data): launch records carry four more keys (submit_sha256, verdict_sha256,
cells_yield_sha256, cells_supply_sha256), and a later supply or extension --submit refuses a verdict or census whose
SHA-256 changed.
DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
CHOICE (made after the data): a supply or extension --submit also needs runs/fr1b/cells_yield.json. Without that
check a supply launch could come first, and then yield_gate.py --census refuses the yield stage, so the yield census
could be lost for good (PRESPEC section 6 orders cells_yield.json, then cells_supply.json).
DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
CHOICE (made after the data): fr1b_job.py and FR-1's launcher join the files that must be committed and unchanged at
--commit, as every executed file is in FR-1.
DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
CHOICE (made after the data): stage_closed() returns not closed while runs/fr1b/launch.lock exists, checked before
and after it reads the files. A --submit writes its entry before its first launch, so without the lock check a
stage at its last allowed --submit read as closed while that --submit was still launching.
DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
CHOICE (made after the data): a stage also can take no more submits once its budget guard fails for one more run at
PLAN_H, against the stage line its latest submit entry records. Committed spend only grows, so every later --submit
would refuse at the guard ("Every --submit passes the stage's budget guard first"), and the stage closes without
waiting for its window to end.
DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
CHOICE (made after the data): --spot is refused with --submit. The only approval, the yield yes, names one
g6e.xlarge on demand per run, and a spot interruption makes a lost run.
DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
CHOICE (made after the data): the RunInstances ClientToken seed carries the submit's n
("fr1|<commit>|<stage>|n<n>|<run ids>"; FR-1's had no n). A later --submit retries a capacity-skipped id with fresh
tokens, so the retry doesn't depend on how EC2 treats a token whose request failed for capacity. That wasn't checked
against EC2's documentation (the build had no network). A reused token would also have come with other parameters,
since a batch's Name tag holds its index in its own submit. Within one --submit the token still covers the CLI's own
retries of a request. Across submits a fresh token means EC2's idempotency can't stop a second launch of a run id
whose first instance has no launch record. The launch records and the S3 status.json check in aws_guards() don't
stop it either while that instance boots, since its user data writes status.json only after the uv install. So the
guard across submits is the lock file's IN FLIGHT note and the live-instance check, in the CHOICEs below.
DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
CHOICE (made after the data): the lock file is the record of what's in flight. Before submit() calls RunInstances
for a batch, it writes an IN FLIGHT note into runs/fr1b/launch.lock and flushes it to disk (write_lock()). The note
holds the batch's run ids, every ClientToken the batch may use, the read-only EC2, S3 and CloudTrail commands that
find its instance, the launch records to add and the steps that clear the lock. Once the batch's launch records are on
disk, or every region and subnet answered a capacity code, the lock goes back to its pid line. So a launcher that
stops in between leaves the note even when no Python code runs (a closed window, taskkill, a crash, a reboot), and a
lock that holds only its pid line, or nothing, means nothing was in flight. An exception or Ctrl+C in between also
appends a note with why, and with the instance when RunInstances answered (hold_lock()). When it comes after the
batch's records were written, the handler puts the lock back to its pid line instead. main() reads the file: it
deletes the lock only when no note was appended and the file holds no more than its pid line (lock_is_bare()). So a
second Ctrl+C that escapes the handler still leaves the note written ahead. The hold is kept even after an EC2 API
error, which most likely started nothing, since a CLI timeout can't be told apart from it safely. A note that can't
be built or written stops the --submit before RunInstances. Every --submit, --close-stage and stage_closed() refuse
while the lock exists. The author (or the main session on his word) follows the note's steps and deletes the lock
only when they say to.
DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
CHOICE (made after the data): submit() writes runs/fr1b/launches.json through _write_json_synced(). The new file is
flushed to disk (os.fsync) before os.replace puts it in place, and on POSIX the folder is flushed after. Only then
does the lock go back to its pid line, itself flushed. So a crash or power loss just after a batch can't leave a
pid-only lock beside a launches.json without the batch's records, as far as the OS keeps its order. Python can't
flush a folder on Windows, so there the rename itself rests on NTFS. _write_json stays FR-1's.
DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
CHOICE (made after the data): submit() and close_stage() write runs/fr1b/submits.json through _write_json_synced()
too, as submit() writes launches.json. So a submit entry is on disk before its --submit's first RunInstances, and a
power loss can't leave fsynced launch records whose submit entry is missing. submits_problems() would refuse those
records for good, and no step in GATES.md recovers from that. _write_json stays FR-1's.
DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
CHOICE (made after the data): the IN FLIGHT note's steps start with runs/fr1b/launches.json. When it already holds a
launch record for every run id the note names, the launcher stopped after writing them, so nothing is added.
Otherwise the note's describe-instances lines are run, and an instance they list gets the note's records, filled in
from that answer. When they list no instance, they're run again no sooner than GONE_GRACE_H (1 h) after the note
was written, the time settle_info() gives EC2 to show a new instance. When they still list none, the note's S3 and
CloudTrail lines are run, since EC2 lists an ended instance for only about an hour (GATES.md section 4.7 and the
main session's decision of 2026-12-13). There is one `aws s3 ls` of each run id's prefix. In S3 only a file the
instance writes counts (status.json, boot.log, job.log or result.json), since the launcher puts job.py and
job.py.lock there before RunInstances. There is one CloudTrail lookup-events of RunInstances per region, kept by
--query to the events that hold one of the batch's ClientTokens. A RunInstances event there with no errorCode gets
the note's records, filled in from that event. Only when EC2, S3 and CloudTrail all find nothing did none start.
The lock is deleted once launches.json holds a record for every run id the note names, whether it was already there
or was just added from an EC2 or CloudTrail answer. It's also deleted once EC2, S3 and CloudTrail all find nothing.
In every other case it stays (the note's steps 1 and 6, GATES.md section 4.7 and the main session's correction of
2026-12-18). The CloudTrail command wasn't checked against AWS's documentation (the build had no network).
DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
CHOICE (made after the data): the note's CloudTrail lines start TRAIL_SLACK_H (1 h) before the note's own time. That
time comes from this machine's clock, and RunInstances follows the note within seconds, so a clock a few seconds
fast could leave the event out of a lookup that started at the note's time.
DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
CHOICE (made after the data): when S3 shows a file the instance wrote but neither EC2 nor CloudTrail shows the
instance, the note says to keep the lock and take it to the author. A launch record needs the instance id, which S3
doesn't hold, and a record with no instance id counts as no launch, so its run id could launch again.
DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
CHOICE (made after the data): for a lock deleted before its note's steps were done, every --submit also lists the
live instances tagged Project=flight-recorder-fr1 and any FR-1b stage (yield, supply or extension) in both regions
(read-only) and refuses any with no launch record (live_instances(), unrecorded_problems()). So a supply --submit
refuses while a yield instance runs unrecorded. FR-1's stages are screen, pilot and main, so no FR-1 instance
carries an FR-1b stage tag.
DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
CHOICE (made after the data): EC2 can answer InvalidInstanceID.NotFound for a short time after RunInstances. FR-1's
instance_info() reads that as "gone", and measure_hours() then makes final hours that are kept for good. Both stay
FR-1's. record_hours() reads "gone" as "unknown" until GONE_GRACE_H (1 h) after the instance's submitted_utc
(settle_info()), so no hours turn final then. An instance that really ends in its first hour gets its final hours at
the first --status after that hour, as FR-1's bound. That costs a wait, never a wrong final. The 1 h wasn't checked
against EC2's documentation (the build had no network). A later --submit also reads every instance of its stage
fresh from EC2 and refuses while any reads a state other than terminated, stopped or gone, or reads unknown
(fresh_state_problems()), whatever instance_hours.json says.
DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
CHOICE (made after the data): status_rows(), FR-1's text otherwise, reads each instance's state through
settle_info(), the state record_hours() uses. A NotFound read under GONE_GRACE_H after launch then shows state
unknown, not LOST, so --collect waits for that run's rc instead of going ahead while it boots, and --status gives no
reason to end a healthy instance by hand.
DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
CHOICE (made after the data): --collect lists the stage's S3 prefix once (read-only `s3 ls --recursive`, as
aws_guards() does). It refuses when that listing lacks a status.json that --status just read, since the listing is
then incomplete. A run whose result.json, job.log, boot.log or status.json is listed but failed to download, or whose
status.json isn't a status of that run, gets nothing copied, not even its status copy. It then has no final rc, so
its stage stays open, and --collect refuses and writes no manifest. Run --collect again. Without this a failed
result.json download left a run with rc 1 and no result file, which the gate classes not run, so a build failure
could pass as no run (PRESPEC section 5 rule 1). Each status copy is S3's status.json with "s3_result_json" added,
"present" when S3 lists the run's result.json, else "absent", so a reader can tell a result file the instance never
uploaded from one --collect didn't fetch. A lost run's copy (lost_status()) gets the same key. A status copy is no
longer a byte copy of S3's file.
DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
CHOICE (made after the data): the shared contract with yield_gate.py for job.log (GR-20, the main session's decision
of 2026-12-13). Each status copy also records "s3_job_log", "present" when S3 lists the run's job.log, else "absent".
MANIFEST.sha256 lists each collected job.log as logs/<run_id>.log and each status copy as status/<run_id>.json,
beside the result files' <run_id>.json lines, in FR-1's `<sha256>  <name>` format. write_manifest() names a file by
its path under runs/fr1b/<stage>/, which for a result file is FR-1's name. yield_gate.py refuses a launched run whose
job.log isn't on disk unless its status copy records "absent", and checks these lines as it checks result files.
DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
CHOICE (made after the data): --collect writes a status copy only when it holds a final rc. A lost run whose hours
aren't final gets none yet (FR-1 kept S3's copy, rc null), so every status copy can be listed in MANIFEST.sha256.
DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
CHOICE (made after the data): --collect never writes other bytes over a job.log or status copy that MANIFEST.sha256
lists. It leaves the file and refuses, as it does for a changed result file.
DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
CHOICE (made after the data): before it spends, and in the dry run, guards() applies the gate's check of the frozen
files to their blobs at --commit (frozen_problems()). PRESPEC.sha256 must bind PRESPEC.md's LF SHA-256, every row of
PRESPEC section 9 must hold a SHA-256, and each of the twelve files section 9 binds (BOUND_FILES) must be at its row.
Only yield_gate.py may instead be named by exactly one GATE_SHA256 line of DEVIATIONS.md, dated from the freeze day
to today, as the gate's self_bound() allows. The gate refuses every verdict and census when a bound file in the
working tree isn't at its row, and it also needs each file the launcher compared to equal its blob at every launch
commit. So a launch from a commit where a bound file is off its row could never be scored. A commit whose
PRESPEC.sha256 doesn't bind its PRESPEC.md, or whose section 9 isn't filled, isn't a frozen one. The parsing copies
yield_gate.py's (prespec_bound_sha, freeze_day, section9_sha, gate_deviation_rows) without importing it, since it
imports numpy and FR-1's event code. A test holds the two equal.
DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
CHOICE (made after the data): once a run has launched, a --submit refuses a --commit at which a file it compares has
other bytes than at the git_commit of any earlier launch record, of any stage (launch_commit_problems()). The files
are guards()' executed set, with the import closure at each earlier commit added. The verdict and each census
compare them with their blobs at every covered launch commit, so after such a launch no working tree could pass
both. yield_gate.py is exempt only while a GATE_SHA256 line names it at --commit, since the gate's own comparison
skips it then. A launch record with no 40-hex git_commit refuses too.
DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
CHOICE (made after the data): _utc() reads the clock through a new _now(), so the tests can set the window's clock.
Its behavior is FR-1's.
DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
"""
import ast
import fnmatch
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "experiments"))
import fr1b_job as J  # noqa: E402  bake(), validate_run(), run_id(), CONDITIONS; FR-1's strip_fr1(), header(), UV
import e1b_registry as R  # noqa: E402  read-only reuse: update_instance_hours / load_instance_hours take a path

STAGES = J.STAGES                    # ("yield", "supply", "extension")
FR1_LAUNCHER = "experiments/fr1_lrspike/launch_fr1_aws.py"   # FR-1's launcher: read below, never imported or edited


def _fr1_literal(name):
    """A module-level literal of FR-1's launcher, parsed from its working-tree file and never imported. The bucket and
    its account stay written in that one file; a --submit checks the file against its blob at --commit."""
    tree = ast.parse((ROOT / FR1_LAUNCHER).read_text(encoding="utf-8"))
    for n in tree.body:
        if isinstance(n, ast.Assign) and len(n.targets) == 1 and getattr(n.targets[0], "id", None) == name:
            return ast.literal_eval(n.value)
    raise ImportError("%s assigns no %s" % (FR1_LAUNCHER, name))


BUCKET = _fr1_literal("BUCKET")      # FR-1's bucket
ACCOUNT = _fr1_literal("ACCOUNT")    # the bucket's account; the caller must be in it
BUCKET_REGION = "us-east-1"
PROFILE = "fr-e1-runner"             # the INSTANCE profile the runs use (E1b's); not the caller
CALLER_PROFILE_DEFAULT = "fr-launcher"
CREDENTIAL_ENV = ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN")
S3_ROOT = "e1/fr1b"                  # under e1/: fr-e1-runner's prefix (scripts/launch_e1b_aws.py:20, :134)
RUNS_DIR = ROOT / "runs" / "fr1b"
LAUNCHES = RUNS_DIR / "launches.json"
INSTANCE_HOURS = RUNS_DIR / "instance_hours.json"
HOURS_SOURCE = RUNS_DIR / "instance_hours_source.json"   # where each final hours value came from
LOCK = RUNS_DIR / "launch.lock"      # held for the whole of a --submit or a --close-stage
SUBMITS = RUNS_DIR / "submits.json"  # every --submit and --close-stage, hash-chained (the submit rule)
VERDICT = RUNS_DIR / "yield_verdict.json"       # yield_gate.py's verdict: supply and extension read its c*
CELLS_YIELD = RUNS_DIR / "cells_yield.json"     # the yield census (yield_gate.py --census): supply and extension
                                                # need it
CELLS_SUPPLY = RUNS_DIR / "cells_supply.json"   # the supply census (yield_gate.py --census): the extension needs it
AUDIT_RAW = "paper/freeze/fr1b_%s/cloudtrail.json"          # gitignored: the raw events hold identity and IP
AUDIT_REDACTED = "runs/fr1b/audit/%s_cloudtrail.json"
AUDIT_KEYS = ("EventId", "EventName", "EventTime", "EventSource", "Resources")
PLAN_PATH = "experiments/fr1b_benign_degrade/plan.json"             # read at --commit
APPROVALS_PATH = "experiments/fr1b_benign_degrade/approvals.json"   # read at HEAD
LAUNCHER = "experiments/fr1b_benign_degrade/launch_fr1b_aws.py"
JOB_MODULE = "experiments/fr1b_benign_degrade/fr1b_job.py"          # bakes every job, from FR-1's template
SCREEN_READ = "experiments/fr1_lrspike/screen_read.py"              # FR-1's, imported unchanged by yield_gate.py
# The analysis and its pre-specification (GATES.md is plan.json's gate_file): committed and unchanged at --commit, so
# the verdict and the census are computed by code fixed before any FR-1b data exists. There's no census script: the
# census is yield_gate.py --census.
ANALYSIS_FILES = ("experiments/fr1b_benign_degrade/yield_gate.py", "experiments/fr1_lrspike/sealed_step.py",
                  "experiments/e1b_offline_gate.py", "experiments/fr1b_benign_degrade/PRESPEC.md",
                  "experiments/fr1b_benign_degrade/PRESPEC.sha256")
REGISTRY = "experiments/e1b_registry.py"
EVENT_FILES = ("experiments/e1_event.py", "experiments/event_candidates/sustained_drop_v2.py")
# The frozen pre-spec and the twelve files its section 9 binds, read at --commit (frozen_problems()); DEVIATIONS.md
# holds the GATE_SHA256 lines yield_gate.py reads, the only route after the freeze (no other bound file has one)
PRESPEC_PATH = "experiments/fr1b_benign_degrade/PRESPEC.md"
PRESPEC_SHA_PATH = "experiments/fr1b_benign_degrade/PRESPEC.sha256"
DEVIATIONS_PATH = "experiments/fr1b_benign_degrade/DEVIATIONS.md"
GATES_PATH = "experiments/fr1b_benign_degrade/GATES.md"
GATE_CODE = "experiments/fr1b_benign_degrade/yield_gate.py"
BOUND_FILES = (GATES_PATH, PLAN_PATH, GATE_CODE, LAUNCHER, JOB_MODULE, "experiments/fr1_lrspike/fr1_job.py",
               SCREEN_READ, "experiments/fr1_lrspike/sealed_step.py", "experiments/e1_event.py",
               "experiments/event_candidates/sustained_drop_v2.py", "experiments/e1b_offline_gate.py",
               "flightrecorder/repro/twin_gate.py")
GATE_ROW = re.compile(r"GATE_SHA256 ([0-9a-f]{64}) ([0-9]{4}-[0-9]{2}-[0-9]{2}) (\S.*)")   # yield_gate.DEVIATION_ROW
E1B_COMMIT = "6b73e22cf9fa00f94d3e33f8f45b228a5dc04f4b"     # E1b's 96 main runs were baked from it (runs/e1b/launches.json)
RECORD_KEYS = ("stage", "run_id", "arm", "task", "seed", "spike_mult", "spike_start", "spike_len", "git_commit",
               "package_sha256", "template_sha256", "lock_sha256", "gate_sha256", "instance_id", "region", "ami",
               "instance_type", "market", "submitted_utc", "s3", "job_sha256",
               # FR-1b: the submit entry it launched under, and the yield verdict and censuses it relied on
               "submit_sha256", "verdict_sha256", "cells_yield_sha256", "cells_supply_sha256")
LOST_RC = "lost"     # the rc --collect writes in the status copy of a lost run whose instance has final hours

# Regions, AMIs and subnets: E1b's (scripts/launch_e1b_aws.py:155-164).
REGIONS = {
    "us-east-1": {"ami": "ami-00803022f231f100e",
                  "subnets": {"us-east-1a": "subnet-0386677a3484341be", "us-east-1b": "subnet-050b222e93f526cd8",
                              "us-east-1c": "subnet-042747a96276b6f96", "us-east-1d": "subnet-028805185f69156e2",
                              "us-east-1e": "subnet-0ca989ad2aa4b4b89", "us-east-1f": "subnet-074261b937ec06406"}},
    "us-east-2": {"ami": "ami-0a2f3a3226fd42ce3",
                  "subnets": {"us-east-2a": "subnet-074b870b48d922f8c", "us-east-2b": "subnet-0c2d1e0b520d8ed3d",
                              "us-east-2c": "subnet-0c20f36c548bb8338"}},
}
REGION_ORDER = ("us-east-1", "us-east-2")
TYPES = (("g6e.xlarge", 1.861),)     # g6e.xlarge only; on-demand list USD/h (experiments/e1b_registry.py:38)
PRICE = dict(TYPES)
PLAN_H = 1.51                        # planning instance-hours per run: FR-1's highest measured run (CHOICE 13)
CAPACITY_CODES = ("InsufficientInstanceCapacity", "SpotMaxPriceTooLow", "Unsupported", "VcpuLimitExceeded",
                  "MaxSpotInstanceCountExceeded")
STAGE_ONCE = ()                      # none: the submit rule (PRESPEC section 8, CHOICE 12) replaces FR-1's rule
RUNS_PER_INSTANCE = {"yield": 1, "supply": 1, "extension": 1}   # one run per instance (PRESPEC section 8)
WAVE_MAX = 18                        # a --submit launches at most 18 run ids (the submit rule)
WINDOW_H = 24                        # a stage's first --submit opens a 24 h window
PROJECT_TAG = "flight-recorder-fr1"  # run_spec()'s Project tag (FR-1's); its Stage tag is the FR-1b stage
LIVE_STATES = ("pending", "running", "stopping", "shutting-down")   # an instance in one of these can still bill
GONE_GRACE_H = 1.0                   # a "gone" read this soon after launch is read as "unknown" (settle_info)
TRAIL_SLACK_H = 1.0                  # the IN FLIGHT note's CloudTrail lines start this long before the note

# Hard stops: E1b's (scripts/launch_e1b_aws.py:176-182).
PER_RUN_MIN = 180
KILL_AFTER_S = 120
STALL_MIN = 45
BACKSTOP_PAD_MIN = 30
BOOT_SLACK_MIN = 15
TICK_S, PUSH_S = 60, 300
VOLUME_GB = 100
DOWN = ("shutting-down", "terminated", "stopping", "stopped", "gone")
ENDED = ("terminated", "stopped", "gone")
_m = re.search(r'^RESULT_PATH = "([^"]+)"', J.UV, re.M)
RESULT_PATH = _m.group(1) if _m else None     # where the baked job writes its result (/tmp/result.json)
_m = re.search(r"^STEPS, GEN, LR, BETA, MAXTOK = (\d+),", J.UV, re.M)
J_STEPS = int(_m.group(1)) if _m else None

USER_DATA = r"""#!/bin/bash
# FR-1 batch instance, written by experiments/fr1_lrspike/launch_fr1_aws.py (E1b's user data, FR-1's paths):
# __N__ run(s) back to back, then power off. It never reads job.log or result.json, so it prints no metric value.
set -u
shutdown -h +__BACKSTOP_MIN__      # backstop first: whatever fails below, the instance powers off (and terminates)
export AWS_DEFAULT_REGION=__BUCKET_REGION__
export HOME="${HOME:-/root}"
W="__WORKDIR__"
RES="__RESULT_PATH__"
S3="__S3_STAGE__"
RUNS="__RUN_IDS__"
mkdir -p "$W" && cd "$W" || exit 1
exec > "$W/boot.log" 2>&1
echo "boot $(date -u +%FT%TZ); backstop +__BACKSTOP_MIN__ min; runs: $RUNS"
CUR=""; JOB=""; WHY=not-run
: > "$W/done.list"

put() { aws s3 cp "$1" "$2" --only-show-errors || echo "upload failed: $2"; }

set_status() {   # set_status FILE RUN_ID RC: {run_id, step, rc, ts}, keeping the step the job last wrote; RC null while running
python3 - "$1" "$2" "$3" <<'PY'
import json, os, sys, time
path, rid, rc = sys.argv[1:4]
step = None
try:
    with open(path) as f:
        d = json.load(f)
    if d.get("run_id") == rid and type(d.get("step")) is int:
        step = d["step"]
except Exception:
    pass
rc = None if rc == "null" else int(rc) if rc.lstrip("-").isdigit() else rc
with open(path + ".tmp", "w") as f:
    json.dump({"run_id": rid, "step": step, "rc": rc, "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}, f)
os.replace(path + ".tmp", path)
PY
}

finish() {       # on any exit: a final rc for every run that has none, boot.log to every run, power off
  trap - EXIT TERM INT HUP
  for R in $RUNS; do
    grep -qx "$R" "$W/done.list" && continue
    if [ "$R" = "$CUR" ]; then
      [ -n "$JOB" ] && kill -TERM "$JOB" 2>/dev/null
      [ -f "$W/run/job.log" ] && put "$W/run/job.log" "$S3/$R/job.log"
      set_status "$W/run/status.json" "$R" interrupted && put "$W/run/status.json" "$S3/$R/status.json"
    else
      rm -f "$W/other.json"
      set_status "$W/other.json" "$R" "$WHY" && put "$W/other.json" "$S3/$R/status.json"
    fi
    echo "$R: final rc written on exit"
  done
  echo "exit $(date -u +%FT%TZ)"
  for R in $RUNS; do put "$W/boot.log" "$S3/$R/boot.log"; done
  shutdown -h now
}
trap finish EXIT
trap 'echo "signal $(date -u +%FT%TZ)"; exit 143' TERM INT HUP

nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
echo "uv==__UV_VERSION__ --hash=sha256:__UV_SHA256__" > "$W/uv-req.txt"
install_uv() { python3 -m pip install -q --only-binary :all: --require-hashes -r "$W/uv-req.txt"; }
install_uv || { apt-get update -q && apt-get install -yq python3-pip && install_uv; } || { WHY=boot-failed; echo "uv install failed"; exit 1; }
python3 -m uv --version
export HF_HOME="$W/hf" UV_CACHE_DIR="$W/uvcache" PYTHONUNBUFFERED=1

for R in $RUNS; do
  CUR="$R"; JOB=""; B="$S3/$R"
  rm -rf "$W/run" "$RES" && mkdir -p "$W/run"
  if ! aws s3 cp "$B/job.py" "$W/run/job.py" --only-show-errors || ! aws s3 cp "$B/job.py.lock" "$W/run/job.py.lock" --only-show-errors; then
    echo "$R: job.py or job.py.lock not found"
    set_status "$W/run/status.json" "$R" no-job && put "$W/run/status.json" "$B/status.json"
    echo "$R" >> "$W/done.list"
    continue
  fi
  set_status "$W/run/status.json" "$R" null && put "$W/run/status.json" "$B/status.json"
  echo "$R: start $(date -u +%FT%TZ)"
  cd "$W/run"
  E1B_STATUS_PATH="$W/run/status.json" timeout --kill-after=__KILL_AFTER_S__ __PER_RUN_MIN__m python3 -m __RUN_ARGS__ > "$W/run/job.log" 2>&1 &
  JOB=$!
  cd "$W"
  STALLED=0; LAST=$(date +%s)
  while kill -0 "$JOB" 2>/dev/null; do
    sleep __TICK_S__ & wait $!
    NOW=$(date +%s)
    M=$(stat -c %Y "$W/run/status.json" 2>/dev/null || echo "$NOW")
    if [ "$STALLED" = 0 ] && [ $((NOW - M)) -gt __STALL_S__ ]; then
      echo "$R: watchdog: status.json unchanged for $((NOW - M)) s, stopping the job"
      STALLED=1; kill -TERM "$JOB" 2>/dev/null
    fi
    if [ $((NOW - LAST)) -ge __PUSH_S__ ]; then put "$W/run/status.json" "$B/status.json"; LAST=$NOW; fi
  done
  wait "$JOB"; RC=$?
  [ "$STALLED" = 1 ] && RC=stalled
  JOB=""
  echo "$R: end rc=$RC $(date -u +%FT%TZ)"
  [ -f "$RES" ] && put "$RES" "$B/result.json"
  put "$W/run/job.log" "$B/job.log"
  put "$W/boot.log" "$B/boot.log"
  set_status "$W/run/status.json" "$R" "$RC" && put "$W/run/status.json" "$B/status.json"
  echo "$R" >> "$W/done.list"
done
CUR=""
echo "all runs done $(date -u +%FT%TZ)"
"""
_UD_KEYS = ("__N__", "__BUCKET_REGION__", "__WORKDIR__", "__RESULT_PATH__", "__S3_STAGE__", "__RUN_IDS__",
            "__BACKSTOP_MIN__", "__UV_VERSION__", "__UV_SHA256__", "__KILL_AFTER_S__", "__PER_RUN_MIN__",
            "__RUN_ARGS__", "__TICK_S__", "__STALL_S__", "__PUSH_S__")


# ------------------------------------------------------------------------------------------
# small helpers (E1b's)
def _now():
    return datetime.now(timezone.utc)


def _utc(now=None):
    return (now or _now()).strftime("%Y-%m-%dT%H:%M:%SZ")


def _write_json(path, obj):
    """Atomic, LF, ASCII."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="ascii", newline="\n") as f:
        f.write(json.dumps(obj, indent=1) + "\n")
    os.replace(tmp, path)


def _git(*args):
    """-> (returncode, stdout bytes). Read-only git only."""
    r = subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True)
    return r.returncode, r.stdout


def resolve(commit):
    rc, out = _git("rev-parse", "--verify", "--quiet", "%s^{commit}" % commit)
    sha = out.decode().strip()
    return sha if rc == 0 and re.fullmatch(r"[0-9a-f]{40}", sha) else None


def blob(rev, path):
    """The committed bytes of path at rev, or None."""
    rc, out = _git("cat-file", "blob", "%s:%s" % (rev, path))
    return out if rc == 0 else None


def same_as_commit(path, rev):
    """None when the working-tree file equals its blob at rev (a CRLF checkout of an LF blob counts as equal)."""
    b = blob(rev, path)
    if b is None:
        return "not committed at %s" % rev[:12]
    f = ROOT / path
    if not f.is_file():
        return "missing from the working tree"
    wt = f.read_bytes()
    return None if wt == b or wt.replace(b"\r\n", b"\n") == b else "differs from its blob at %s" % rev[:12]


def template_of(src):
    """The UV string assigned in a job module's source (bytes or str), or None."""
    try:
        tree = ast.parse(src.decode("utf-8") if isinstance(src, bytes) else src)
    except (SyntaxError, UnicodeDecodeError):
        return None
    for n in tree.body:
        if isinstance(n, ast.Assign) and len(n.targets) == 1 and getattr(n.targets[0], "id", None) == "UV" \
                and isinstance(n.value, ast.Constant) and isinstance(n.value.value, str):
            return n.value.value
    return None


# ---- the caller (the AWS identity that launches), never the instance profile
def caller_profile(env=None):
    env = os.environ if env is None else env
    return env.get("AWS_PROFILE") or CALLER_PROFILE_DEFAULT


def env_problem(env=None):
    """None, or why the environment is refused: access keys in the environment are not the profile's."""
    env = os.environ if env is None else env
    set_ = [k for k in CREDENTIAL_ENV if env.get(k)]
    return ("%s set in the environment; unset it so every call uses profile %s" % (", ".join(set_), caller_profile(env))
            if set_ else None)


def caller_problem(ident, allow_root=False):
    """None for an identity of the bucket's account that is not the root user (or is the root user, when allow_root:
    --allow-root with the author's recorded yes, root_consent_problem), else why it is refused. ident is
    `aws sts get-caller-identity` output {UserId, Account, Arn}."""
    arn = (ident or {}).get("Arn") if isinstance(ident, dict) else None
    if not isinstance(arn, str) or not arn.startswith("arn:"):
        return "sts get-caller-identity returned no ARN"
    if (arn.endswith(":root") or re.fullmatch(r"arn:aws[\w-]*:iam::\d{12}:root", arn)) and not allow_root:
        return ("the caller is the account root user (%s); launch as fr-launcher (step 43), or pass --allow-root with "
                "the author's dated, quoted yes to a root launch in %s at HEAD (\"caller_root\")"
                % (arn.split(":")[-1], APPROVALS_PATH))
    if str(ident.get("Account")) != ACCOUNT:
        return "the caller's account is not the bucket's (%s)" % ACCOUNT
    return None


def _aws_exe():
    return shutil.which("aws") or "aws"


def aws_argv(region, args, profile=None):
    """The aws CLI argv: the arguments, then --region, --output json and --profile <caller profile>."""
    return [_aws_exe(), *args, "--region", region, "--output", "json", "--profile", profile or caller_profile()]


def s3_argv(args, profile=None):
    quiet = [] if args[0] == "ls" else ["--only-show-errors"]      # the real `aws s3 ls` rejects the option
    return [_aws_exe(), "s3", *args, "--region", BUCKET_REGION, *quiet, "--profile", profile or caller_profile()]


_CALLER = {"checked": None, "allow_root": False}    # allow_root is set only by main() after root_consent_problem()


def check_caller(run=None):
    """Before the first AWS call of a command: refuse keys in the environment, then a root or foreign caller.
    -> the caller's ARN. run(argv) -> CompletedProcess, for tests."""
    if _CALLER["checked"]:
        return _CALLER["checked"]
    why = env_problem()
    if why:
        raise SystemExit("REFUSE: " + why)
    run = run or (lambda argv: subprocess.run(argv, capture_output=True, text=True))
    r = run(aws_argv(BUCKET_REGION, ["sts", "get-caller-identity"]))
    if r.returncode != 0:
        raise SystemExit("REFUSE: aws sts get-caller-identity failed with profile %s: %s"
                         % (caller_profile(), (r.stderr or "").strip()[-300:]))
    try:
        ident = json.loads(r.stdout)
    except ValueError:
        ident = None
    why = caller_problem(ident, bool(_CALLER.get("allow_root")))
    if why:
        raise SystemExit("REFUSE: " + why)
    _CALLER["checked"] = ident["Arn"]
    return ident["Arn"]


def aws(region, *args):
    """aws CLI -> parsed JSON (None for empty output), as the caller profile. RuntimeError carries the CLI's error."""
    check_caller()
    r = subprocess.run(aws_argv(region, list(args)), capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError("aws %s failed: %s" % (" ".join(args[:2]), (r.stderr or "").strip()[-600:]))
    return json.loads(r.stdout) if r.stdout.strip() else None


def s3(*args):
    """aws s3 ... against the bucket's region, as the caller profile -> (returncode, stdout, stderr)."""
    check_caller()
    r = subprocess.run(s3_argv(list(args)), capture_output=True, text=True)
    return r.returncode, r.stdout, r.stderr


def _code(err):
    msg = str(err)
    return msg.split("An error occurred (")[-1].split(")")[0] if "An error occurred (" in msg else ""


def stage_key(stage):
    """The stage's S3 key prefix inside the bucket: e1/fr1b/<stage>."""
    if stage not in STAGES:
        raise ValueError("unknown stage %r" % stage)
    return "%s/%s" % (S3_ROOT, stage)


def prefix(stage, rid):
    return "s3://%s/%s/%s" % (BUCKET, stage_key(stage), rid)


def result_dir(stage):
    return RUNS_DIR / stage


# ------------------------------------------------------------------------------------------
# plan (read at --commit) and approvals (read at HEAD)
def plan_rows(plan, stage, cstar=None):
    """plan.json's runs for stage -> [(arm, task, seed, m, s, k)], each checked with fr1b_job.validate_run, each one
    of the two conditions (fr1b_job.condition_of), no run id twice. Yield reads its "runs". Supply and extension read
    "runs_by_condition"[cstar] only, cstar being the condition the yield verdict supplied, and refuse a row of the
    other condition there. SystemExit with the reason otherwise."""
    if not isinstance(plan, dict) or not isinstance(plan.get("stages"), dict):
        raise SystemExit("REFUSE: %s has no 'stages' object" % PLAN_PATH)
    st = plan["stages"].get(stage)
    if stage == "yield":
        runs = st.get("runs") if isinstance(st, dict) else None
    else:
        if cstar not in J.CONDITIONS:
            raise SystemExit("REFUSE: stage %s launches only the supplied condition's rows, and no supplied condition "
                             "is known (runs/fr1b/yield_verdict.json)" % stage)
        byc = st.get("runs_by_condition") if isinstance(st, dict) else None
        runs = byc.get(cstar) if isinstance(byc, dict) else None
    if not isinstance(runs, list) or not runs:
        raise SystemExit("REFUSE: %s lists no runs for stage %s%s" % (PLAN_PATH, stage,
                                                                     " at %s" % cstar if stage != "yield" else ""))
    rows, seen = [], set()
    for i, e in enumerate(runs):
        if isinstance(e, dict):
            e = [e.get(k) for k in ("arm", "task", "seed", "spike_mult", "spike_start", "spike_len")]
        if not isinstance(e, (list, tuple)) or len(e) != 6:
            raise SystemExit("REFUSE: %s stage %s run %d is not [arm, task, seed, spike_mult, spike_start, "
                             "spike_len]" % (PLAN_PATH, stage, i))
        arm, task, seed, m, s, k = e
        try:
            m, s, k = J.validate_run(arm, task, seed, stage, m, s, k)
            cond = J.condition_of(m, s, k)
        except ValueError as err:
            raise SystemExit("REFUSE: %s stage %s run %d: %s" % (PLAN_PATH, stage, i, err))
        if cond is None:
            raise SystemExit("REFUSE: %s stage %s run %d: spike (%r, %r, %r) is neither I1 nor I2"
                             % (PLAN_PATH, stage, i, m, s, k))
        if stage != "yield" and cond != cstar:
            raise SystemExit("REFUSE: %s stage %s run %d is a row of %s, not of the supplied condition %s"
                             % (PLAN_PATH, stage, i, cond, cstar))
        rid = J.run_id(arm, task, seed, m, s, k)
        if rid in seen:
            raise SystemExit("REFUSE: %s stage %s lists %s twice" % (PLAN_PATH, stage, rid))
        seen.add(rid)
        rows.append((arm, task, seed, m, s, k))
    return rows


def plan_ceiling(plan, stage):
    """(USD, instance-hours) ceiling of the stage in plan.json, or SystemExit."""
    st = plan["stages"][stage]
    usd, h = st.get("ceiling_usd"), st.get("ceiling_gpu_h")
    for name, v in (("ceiling_usd", usd), ("ceiling_gpu_h", h)):
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not v > 0:
            raise SystemExit("REFUSE: %s stage %s has no positive %s" % (PLAN_PATH, stage, name))
    return float(usd), float(h)


def rid_of(row):
    return J.run_id(*row)


# Approval cells (E1b's rule, scripts/launch_e1b_aws.py:525-569): a real date and quoted words, nothing that says the
# step has not happened yet. A false refusal only means the cell is reworded; a false pass spends without a yes.
_NOT_YET = re.compile(r"\b(not|tbd|awaiting|pending|none yet)\b", re.I)
_QUOTED = re.compile('"[^"]*\\w[^"]*"|\u201c[^\u201d]*\\w[^\u201d]*\u201d')


def _has_date(cell):
    for m in re.finditer(r"\b(\d{4}-\d{2}-\d{2})\b", cell):
        try:
            datetime.strptime(m.group(1), "%Y-%m-%d")
            return True
        except ValueError:
            pass
    return False


def approval_problem(cell):
    """None when the cell holds a YYYY-MM-DD date and the author's words in quotes, else why not."""
    cell = (cell or "").strip() if isinstance(cell, str) else ""
    if not cell:
        return "is empty"
    m = _NOT_YET.search(cell)
    if m:
        return "says %r" % m.group(0)
    if not _has_date(cell):
        return "has no YYYY-MM-DD date"
    if not _QUOTED.search(cell):
        return "has no quoted words of the author's"
    return None


# ---- OpenTimestamps receipts (E1b's parser, scripts/launch_e1b_aws.py:573-649)
OTS_MAGIC = b"\x00OpenTimestamps\x00\x00Proof\x00\xbf\x89\xe2\xe8\x84\xe8\x92\x94"
OTS_ATTESTATIONS = {bytes.fromhex("83dfe30d2ef90c8e"): "pending", bytes.fromhex("0588960d73d71901"): "Bitcoin"}
OTS_UNARY = (0x02, 0x03, 0x08, 0x67, 0xf2, 0xf3)
OTS_BINARY = (0xf0, 0xf1)


def ots_problem(data, digest):
    """None when data is a complete OpenTimestamps proof of digest holding a pending or Bitcoin attestation."""
    if data[:31] != OTS_MAGIC:
        return "is not an OpenTimestamps file"
    if data[31:33] != b"\x01\x08":
        return "is not an OpenTimestamps version 1 proof of a SHA-256 file digest"
    if data[33:65] != digest:
        return "stamps another file digest, not the gate file's sha256"
    if len(data) == 65:
        return "is a bare header with no timestamp operation or attestation after it"
    pos, found = [65], []

    def byte():
        if pos[0] >= len(data):
            raise ValueError("truncated")
        pos[0] += 1
        return data[pos[0] - 1]

    def varbytes(most, least=0):
        n, shift = 0, 0
        while True:
            b = byte()
            n |= (b & 0x7f) << shift
            if not b & 0x80:
                break
            shift += 7
            if shift > 63:
                raise ValueError("bad length")
        if not least <= n <= most or pos[0] + n > len(data):
            raise ValueError("bad length %d" % n)
        pos[0] += n

    def branch(tag, depth):
        if tag == 0x00:
            if pos[0] + 8 > len(data):
                raise ValueError("truncated attestation")
            found.append(data[pos[0]:pos[0] + 8])
            pos[0] += 8
            varbytes(8192)
        elif tag in OTS_BINARY:
            varbytes(4096, 1)
            timestamp(depth - 1)
        elif tag in OTS_UNARY:
            timestamp(depth - 1)
        else:
            raise ValueError("unknown operation 0x%02x at byte %d" % (tag, pos[0] - 1))

    def timestamp(depth):
        if depth <= 0:
            raise ValueError("nested too deeply")
        tag = byte()
        while tag == 0xff:
            branch(byte(), depth)
            tag = byte()
        branch(tag, depth)

    try:
        timestamp(256)
        if pos[0] != len(data):
            raise ValueError("%d byte(s) after the timestamp" % (len(data) - pos[0]))
    except ValueError as e:
        return "is not a well-formed OpenTimestamps proof (%s)" % e
    if not {OTS_ATTESTATIONS[t] for t in found if t in OTS_ATTESTATIONS}:
        return "holds no pending or Bitcoin attestation"
    return None


def approvals_problems(appr, stage, ceiling_usd, gate_digest, receipt_bytes):
    """Refusals from approvals.json (as read at HEAD) for stage: the stage's yes ({"usd", "words"}) with the plan's
    USD ceiling, and the gate file's stamp decision ({"kind": "ots", "receipt": path} whose receipt stamps the gate
    file's sha256, or {"kind": "declined", "words": ...}). receipt_bytes(path) -> bytes or None."""
    fail = []
    if not isinstance(appr, dict):
        return ["%s is not a JSON object" % APPROVALS_PATH]
    st = (appr.get("stages") or {}).get(stage) if isinstance(appr.get("stages"), dict) else None
    if not isinstance(st, dict):
        fail.append("%s has no approval for stage %s" % (APPROVALS_PATH, stage))
    else:
        why = approval_problem(st.get("words"))
        if why:
            fail.append("%s stage %s: the approval %s" % (APPROVALS_PATH, stage, why))
        usd = st.get("usd")
        if isinstance(usd, bool) or not isinstance(usd, (int, float)) or abs(float(usd) - ceiling_usd) > 1e-9:
            fail.append("%s stage %s: approved USD %r is not plan.json's ceiling %.2f"
                        % (APPROVALS_PATH, stage, usd, ceiling_usd))
    stamp = appr.get("stamp")
    if not isinstance(stamp, dict) or stamp.get("kind") not in ("ots", "declined"):
        fail.append("%s has no stamp decision for the gate file ({\"kind\": \"ots\"|\"declined\"})" % APPROVALS_PATH)
    elif stamp["kind"] == "declined":
        why = approval_problem(stamp.get("words"))
        if why:
            fail.append("%s: the stamp decline %s" % (APPROVALS_PATH, why))
    else:
        path = stamp.get("receipt")
        data = receipt_bytes(path) if isinstance(path, str) else None
        if data is None:
            fail.append("the gate file's OpenTimestamps receipt %r is not committed at HEAD" % (path,))
        elif gate_digest is None:
            fail.append("no gate file digest to check the receipt against")
        else:
            why = ots_problem(data, gate_digest)
            if why:
                fail.append("receipt %s %s" % (path, why))
    return fail


def _approvals_at_head():
    """(approvals.json at HEAD as a dict or None, why not or None). The working-tree file must equal the blob."""
    why = same_as_commit(APPROVALS_PATH, "HEAD")
    if why:
        return None, "%s %s" % (APPROVALS_PATH, why)
    raw = blob("HEAD", APPROVALS_PATH)
    try:
        appr = json.loads(raw.decode("utf-8")) if raw is not None else None
    except (ValueError, UnicodeDecodeError):
        appr = None
    if not isinstance(appr, dict):
        return None, "%s is not committed at HEAD as a JSON object" % APPROVALS_PATH
    return appr, None


def root_consent_problem(appr=None):
    """None when approvals.json (at HEAD, unless appr is given) holds the author's dated, quoted yes to launching as
    the account root user: {"caller_root": {"words": "YYYY-MM-DD \"<his words>\""}}. Else why --allow-root is
    refused. The words are checked as every approval cell is (approval_problem); the launcher cannot check what they
    say, so whoever writes the cell copies the author's own words, never a paraphrase."""
    if appr is None:
        appr, why = _approvals_at_head()
        if why:
            return why
    cell = appr.get("caller_root") if isinstance(appr, dict) else None
    if not isinstance(cell, dict):
        return "%s has no \"caller_root\" approval (the author's yes to a launch as the root user)" % APPROVALS_PATH
    why = approval_problem(cell.get("words"))
    return None if why is None else "%s caller_root: the approval %s" % (APPROVALS_PATH, why)


# ------------------------------------------------------------------------------------------
# launch records and spend
def load_launches():
    if not LAUNCHES.exists():
        return []
    recs = json.loads(LAUNCHES.read_text(encoding="utf-8"))
    if not isinstance(recs, list):
        raise SystemExit("REFUSE: runs/fr1b/launches.json is not a list of launch records")
    return recs


def stage_records(stage, recs=None):
    return [r for r in (load_launches() if recs is None else recs) if r.get("stage") == stage and r.get("instance_id")]


def launched_ids(recs):
    return {r["run_id"] for r in recs if r.get("instance_id")}


# ------------------------------------------------------------------------------------------
# the submit rule and stage closure (PRESPEC.md section 8, CHOICE 12; GATES.md section 7; the words are in the module
# docstring), and the supply and extension inputs (PRESPEC section 6)
SUBMIT_KINDS = ("submit", "close")


def entry_sha256(entry):
    """SHA-256 of one submits.json entry: its JSON with sorted keys, no spaces, ASCII. The next entry carries it as
    "prev_sha256", so a change to an earlier entry breaks the chain."""
    return hashlib.sha256(json.dumps(entry, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
                          .encode("ascii")).hexdigest()


def load_submits():
    """runs/fr1b/submits.json -> its list of entries ([] when absent), or SystemExit when it isn't a JSON list."""
    if not SUBMITS.exists():
        return []
    try:
        d = json.loads(SUBMITS.read_text(encoding="utf-8"))
    except ValueError as e:
        raise SystemExit("REFUSE: runs/fr1b/submits.json is not JSON: %s" % e)
    if not isinstance(d, list):
        raise SystemExit("REFUSE: runs/fr1b/submits.json is not a list of entries")
    return d


def stage_submits(entries, stage):
    return [e for e in entries if isinstance(e, dict) and e.get("kind") == "submit" and e.get("stage") == stage]


def stage_close(entries, stage):
    """The stage's --close-stage entry, or None."""
    return next((e for e in entries if isinstance(e, dict) and e.get("kind") == "close" and e.get("stage") == stage),
                None)


def max_submits(n_runs):
    """A stage of n runs gets at most ceil(n/18) + 1 submits: yield (18 runs) 2, supply (30) 3, extension (57) 5."""
    return int(math.ceil(n_runs / float(WAVE_MAX))) + 1


def entry_ceiling(e):
    """A submit entry's stage line (ceiling_usd, ceiling_gpu_h) as floats, or None when either isn't a positive
    number."""
    vals = (e.get("ceiling_usd"), e.get("ceiling_gpu_h")) if isinstance(e, dict) else (None, None)
    if all(isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0 for v in vals):
        return float(vals[0]), float(vals[1])
    return None


def hours_final(hours, iid):
    """True when instance_hours.json holds final hours for the instance (it has ended and its hours won't change)."""
    h = hours.get(iid) if isinstance(hours, dict) else None
    v = h.get("hours") if isinstance(h, dict) else None
    return isinstance(h, dict) and h.get("final") is True and isinstance(v, (int, float)) and not isinstance(v, bool)


def submits_problems(entries, recs):
    """Why runs/fr1b/submits.json and the launch records can't be trusted, as a list (empty = fine).
    The chain: the first entry's prev_sha256 is null, every later one carries entry_sha256 of the entry before.
    Each entry: kind "submit" or "close", an FR-1b stage, a UTC time no earlier than the entry before.
    A submit: n counting the stage's submits from 1, a 40-hex commit, stage_run_ids the same as the stage's first
    submit's, run_ids (at most WAVE_MAX) all among them, a positive stage line (entry_ceiling), and no submit after
    the stage's close.
    A close: the author's dated, quoted words, once per stage, after the stage's first submit.
    Every launch record with an instance belongs to a submit entry of its stage that lists its run id (its
    submit_sha256), and no run id has two launch records."""
    fail, last_t, count, first_ids, closed, by_sha = [], None, {}, {}, set(), {}
    for i, e in enumerate(entries):
        where = "runs/fr1b/submits.json entry %d" % i
        want = None if i == 0 else entry_sha256(entries[i - 1])
        if not isinstance(e, dict):
            fail.append("%s is not a JSON object" % where)
            continue
        if e.get("prev_sha256") != want:
            fail.append("%s: prev_sha256 is not the SHA-256 of the entry before it (an earlier entry was changed, "
                        "removed or added)" % where)
        kind, stage = e.get("kind"), e.get("stage")
        if kind not in SUBMIT_KINDS or stage not in STAGES:
            fail.append("%s: kind %r or stage %r is unknown" % (where, kind, stage))
            continue
        t = _parse_utc(e.get("utc")) if isinstance(e.get("utc"), str) else None
        if t is None:
            fail.append("%s has no UTC time" % where)
        elif last_t is not None and t < last_t:
            fail.append("%s is dated before the entry before it" % where)
        last_t = t if t is not None else last_t
        if kind == "close":
            why = approval_problem(e.get("words"))
            if why:
                fail.append("%s: --close-stage of %s without the author's dated, quoted word: the word %s"
                            % (where, stage, why))
            if stage in closed:
                fail.append("%s closes stage %s a second time" % (where, stage))
            if not count.get(stage):
                fail.append("%s closes stage %s before its first --submit" % (where, stage))
            closed.add(stage)
            continue
        if stage in closed:
            fail.append("%s is a --submit of stage %s after its --close-stage" % (where, stage))
        count[stage] = count.get(stage, 0) + 1
        if e.get("n") != count[stage]:
            fail.append("%s: n is %r, not %d" % (where, e.get("n"), count[stage]))
        if not (isinstance(e.get("commit"), str) and re.fullmatch(r"[0-9a-f]{40}", e["commit"])):
            fail.append("%s has no 40-hex commit" % where)
        sids, ids = e.get("stage_run_ids"), e.get("run_ids")
        if not (isinstance(sids, list) and sids and all(isinstance(x, str) for x in sids)
                and len(set(sids)) == len(sids)):
            fail.append("%s: stage_run_ids is not a list of distinct run ids" % where)
            sids = []
        if stage in first_ids and sids != first_ids[stage]:
            fail.append("%s: stage_run_ids differ from stage %s's first --submit" % (where, stage))
        first_ids.setdefault(stage, sids)
        if not (isinstance(ids, list) and all(isinstance(x, str) for x in ids)):
            fail.append("%s: run_ids is not a list of run ids" % where)
            ids = []
        if len(ids) > WAVE_MAX:
            fail.append("%s lists %d run ids, more than %d" % (where, len(ids), WAVE_MAX))
        stray = [x for x in ids if x not in sids]
        if stray:
            fail.append("%s lists run ids outside the stage's plan: %s" % (where, ", ".join(stray)))
        for f in ("verdict_sha256", "cells_yield_sha256", "cells_supply_sha256"):
            v = e.get(f)
            if v is not None and not (isinstance(v, str) and re.fullmatch(r"[0-9a-f]{64}", v)):
                fail.append("%s: %s is not a SHA-256" % (where, f))
        if entry_ceiling(e) is None:
            fail.append("%s has no positive ceiling_usd and ceiling_gpu_h (the stage line it ran under)" % where)
        by_sha[entry_sha256(e)] = (stage, set(ids))
    seen = set()
    for r in recs:
        if not isinstance(r, dict) or not r.get("instance_id"):
            continue
        rid, st = r.get("run_id"), r.get("stage")
        if rid in seen:
            fail.append("run id %s has two launch records (every run id launches at most once)" % rid)
        seen.add(rid)
        got = by_sha.get(r.get("submit_sha256"))
        if got is None or got[0] != st or rid not in got[1]:
            fail.append("launch record %s (stage %s) belongs to no --submit entry in runs/fr1b/submits.json that "
                        "lists it" % (rid, st))
    return fail


def submit_limits(stage, entries, n_runs, now=None, recs=None, hours=None):
    """Why stage can take no more --submit under the rule's own terms, as a list (empty = it can): its
    --close-stage, its count at ceil(n/18) + 1, its 24 h window gone by, or (when recs is given) its budget guard
    failing for one more run at PLAN_H against the stage line its latest submit entry records. Committed spend only
    grows, so a guard that fails for one run fails for every later --submit. The wait for earlier instances to end
    isn't here: that one lifts by itself."""
    now = now or _now()
    out = []
    c = stage_close(entries, stage)
    if c is not None:
        out.append("stage %s was closed by --close-stage at %s on the author's word %s"
                   % (stage, c.get("utc"), c.get("words")))
    subs = stage_submits(entries, stage)
    most = max_submits(n_runs)
    if len(subs) >= most:
        out.append("stage %s has had %d --submit(s), the most a stage of %d runs gets (ceil(%d/%d) + 1 = %d)"
                   % (stage, len(subs), n_runs, n_runs, WAVE_MAX, most))
    if subs:
        t0 = _parse_utc(subs[0].get("utc"))
        if t0 is None or now >= t0 + timedelta(hours=WINDOW_H):
            out.append("stage %s's %d h window opened at %s and has ended" % (stage, WINDOW_H, subs[0].get("utc")))
    ceiling = entry_ceiling(subs[-1]) if subs else None
    if recs is not None and ceiling is not None:
        why = budget_guard(stage, [None], recs, [], hours or {}, ceiling)
        if why:
            out.append("stage %s can't pass its budget guard for one more run, and committed spend only grows: %s"
                       % (stage, why[0]))
    return out


def submit_problems(stage, entries, recs, hours, stage_rids, now=None):
    """Refusals of a --submit of stage under the submit rule, as a list: submits.json and the launch records agree;
    the stage can take another submit (count, window, --close-stage, budget guard for one more run); its planned run
    ids are the ones its first submit recorded; and every instance from its earlier submits has ended, i.e. has final
    hours."""
    fail = submits_problems(entries, recs)
    fail += submit_limits(stage, entries, len(stage_rids), now, recs, hours)
    subs = stage_submits(entries, stage)
    if subs and subs[0].get("stage_run_ids") != list(stage_rids):
        fail.append("stage %s's planned run ids are not the ones its first --submit recorded" % stage)
    if subs:
        running = sorted({r["instance_id"] for r in stage_records(stage, recs)
                          if not hours_final(hours, r["instance_id"])})
        if running:
            fail.append("stage %s: %d instance(s) from its earlier --submit(s) have no final hours yet (%s); a later "
                        "--submit comes after every one has ended. Run --status, then --submit again"
                        % (stage, len(running), ", ".join(running)))
    return fail


def submit_state(stage, entries, n_runs, now=None, recs=None, hours=None):
    """One line for the dry run: the stage's submits used, its window, its --close-stage and (with recs) its budget
    guard for one more run."""
    subs = stage_submits(entries, stage)
    parts = ["%d of %d --submit(s) used" % (len(subs), max_submits(n_runs))]
    t0 = _parse_utc(subs[0].get("utc")) if subs else None
    parts.append("window %s to %s" % (subs[0].get("utc"), _utc(t0 + timedelta(hours=WINDOW_H))) if t0 else
                 "the first --submit opens a %d h window" % WINDOW_H)
    lim = submit_limits(stage, entries, n_runs, now, recs, hours)
    if lim:
        parts.append("no more submits: " + "; ".join(lim))
    return ", ".join(parts)


def next_wave(rows, recs, n=None):
    """The next --submit's rows: in plan order, the first n (WAVE_MAX) whose run id has no launch record. A run
    skipped for capacity has none, so it stays here; a launched run never comes back, whatever became of its
    instance."""
    done = launched_ids(recs)
    return [r for r in rows if rid_of(r) not in done][:WAVE_MAX if n is None else n]


def collected_rc(stage, rid):
    """The rc in the run's status.json as --collect copied it (runs/fr1b/<stage>/status/<run_id>.json), or None
    when the copy, its run id or its rc is missing. A lost run's copy holds LOST_RC (lost_status)."""
    try:
        d = json.loads((result_dir(stage) / "status" / (rid + ".json")).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return d.get("rc") if isinstance(d, dict) and d.get("run_id") == rid else None


LOCK_HELD = ("runs/fr1b/launch.lock exists: a --submit or --close-stage is running, or one was killed, or a "
             "--submit stopped mid-launch (an IN FLIGHT note in the file; see write_lock, hold_lock and acquire_lock)")


def stage_closed(stage, now=None):
    """(closed, why) for stage under the closure rule, word for word: "A stage is closed when every launched run has
    a final rc and final hours, and either the stage can take no more submits or every run id of the stage has a
    launch record." Reads runs/fr1b/submits.json, launches.json and instance_hours.json (SUBMITS, LAUNCHES and
    INSTANCE_HOURS) and each launched run's status.json as --collect copied it (collected_rc). A final rc is a
    non-null rc there, LOST_RC included; final hours are a final entry in instance_hours.json. The stage's run ids
    are the stage_run_ids its first --submit recorded (plan.json's at --commit; c*'s rows for supply and extension).
    Not closed while runs/fr1b/launch.lock (LOCK) exists, checked before and after the files are read: a --submit
    writes its entry before its first launch, so a stage at its last allowed --submit would otherwise read as closed
    while that --submit is still launching. No AWS call, no git. yield_gate.py and its --census run only when this
    returns closed."""
    if stage not in STAGES:
        return False, "unknown stage %r" % (stage,)
    if LOCK.exists():
        return False, LOCK_HELD
    got = _stage_closed(stage, now)
    if LOCK.exists():
        return False, LOCK_HELD
    return got


def _stage_closed(stage, now=None):
    """stage_closed() without the lock check."""
    try:
        entries, recs = load_submits(), load_launches()
    except SystemExit as e:
        return False, str(e).replace("REFUSE: ", "")
    bad = submits_problems(entries, recs)
    if bad:
        return False, "; ".join(bad)
    subs = stage_submits(entries, stage)
    if not subs:
        return False, "stage %s has no --submit in runs/fr1b/submits.json" % stage
    stage_rids = subs[0]["stage_run_ids"]
    hours = R.load_instance_hours(INSTANCE_HOURS)
    srecs = stage_records(stage, recs)
    waiting = []
    for r in srecs:
        miss = [w for w, ok in (("final rc", collected_rc(stage, r["run_id"]) is not None),
                                ("final hours", hours_final(hours, r["instance_id"]))) if not ok]
        if miss:
            waiting.append("%s (no %s)" % (r["run_id"], " and no ".join(miss)))
    if waiting:
        return False, ("stage %s isn't closed: %d launched run(s) lack a final rc or final hours: %s. Run --status "
                       "and --collect" % (stage, len(waiting), ", ".join(waiting)))
    limits = submit_limits(stage, entries, len(stage_rids), now, recs, hours)
    left = [x for x in stage_rids if x not in {r["run_id"] for r in srecs}]
    if left and not limits:
        return False, ("stage %s isn't closed: %d of its %d run ids have no launch record, and it can take another "
                       "--submit (%s)" % (stage, len(left), len(stage_rids), submit_state(stage, entries,
                                                                                            len(stage_rids), now)))
    if not left:
        return True, ("stage %s is closed: each of its %d run ids has a launch record, and every launched run has a "
                      "final rc and final hours" % (stage, len(stage_rids)))
    return True, ("stage %s is closed: it can take no more submits (%s), and every launched run has a final rc and "
                  "final hours. Its %d run id(s) without a launch record are not run"
                  % (stage, "; ".join(limits), len(left)))


def close_stage(stage, words, commit=None, now=None):
    """--close-stage: end stage's submits early on the author's dated, quoted word, which submits.json records.
    Refused without that word, when submits.json and the launch records disagree, before the stage's first --submit,
    or when the stage was closed already. No AWS call. main() holds runs/fr1b/launch.lock around it."""
    why = approval_problem(words)
    if why:
        raise SystemExit("REFUSE: --close-stage runs only on the author's dated, quoted word "
                         "(--words='YYYY-MM-DD \"<his words>\"'): the word %s" % why)
    entries, recs = load_submits(), load_launches()
    fail = submits_problems(entries, recs)
    if not stage_submits(entries, stage):
        fail.append("stage %s has had no --submit, so there are no submits to end early" % stage)
    if stage_close(entries, stage) is not None:
        fail.append("stage %s was closed already" % stage)
    sha = resolve(commit or "HEAD")
    if sha is None:
        fail.append("commit %r is unknown" % (commit or "HEAD"))
    if fail:
        raise SystemExit("\n".join("REFUSE: %s" % f for f in fail))
    ent = {"kind": "close", "stage": stage, "utc": _utc(now), "commit": sha, "words": words.strip(),
           "prev_sha256": entry_sha256(entries[-1])}
    _write_json_synced(SUBMITS, entries + [ent])
    print("CLOSED stage %s to further --submit on the author's word %s (runs/fr1b/submits.json). The yield gate and "
          "the census wait until every launched run has a final rc and final hours (stage_closed)."
          % (stage, ent["words"]))
    return 0


def stage_inputs(stage, recs=None, hours=None, entries=None):
    """What a supply or extension --submit needs beyond its approval: runs/fr1b/yield_verdict.json with "decision"
    SUPPLY and "supplied_condition" I1 or I2 (c*), runs/fr1b/cells_yield.json (the yield census, so it can't be
    skipped: PRESPEC section 6 orders cells_yield.json, then cells_supply.json), final hours for every yield
    instance, and for the extension runs/fr1b/cells_supply.json. Of the verdict only those two keys and its SHA-256
    are read; of each census only its SHA-256. An earlier supply or extension --submit that recorded another SHA-256
    of any of them is refused too. Yield needs none of it.
    -> {"fail": [...], "cstar", "verdict_sha256", "cells_yield_sha256", "cells_supply_sha256"}."""
    out = {"fail": [], "cstar": None, "verdict_sha256": None, "cells_yield_sha256": None, "cells_supply_sha256": None}
    if stage == "yield":
        return out
    fail = out["fail"]
    if not VERDICT.is_file():
        fail.append("stage %s needs runs/fr1b/yield_verdict.json (yield_gate.py's verdict on the closed yield "
                    "stage), and there is none" % stage)
    else:
        raw = VERDICT.read_bytes()
        out["verdict_sha256"] = hashlib.sha256(raw).hexdigest()
        try:
            v = json.loads(raw.decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            v = None
        if not isinstance(v, dict):
            fail.append("runs/fr1b/yield_verdict.json is not a JSON object")
        elif v.get("decision") != "SUPPLY":
            fail.append("runs/fr1b/yield_verdict.json's decision is %r, not SUPPLY, so there is no %s stage"
                        % (v.get("decision"), stage))
        elif v.get("supplied_condition") not in J.CONDITIONS:
            fail.append("runs/fr1b/yield_verdict.json names no supplied condition (%r)"
                        % (v.get("supplied_condition"),))
        else:
            out["cstar"] = v["supplied_condition"]
    if not CELLS_YIELD.is_file():
        fail.append("stage %s needs runs/fr1b/cells_yield.json (the yield census, yield_gate.py --census, which runs "
                    "once the yield stage closes and before any supply launch), and there is none" % stage)
    else:
        out["cells_yield_sha256"] = hashlib.sha256(CELLS_YIELD.read_bytes()).hexdigest()
    recs = load_launches() if recs is None else recs
    hours = R.load_instance_hours(INSTANCE_HOURS) if hours is None else hours
    open_ = sorted({r["instance_id"] for r in stage_records("yield", recs) if not hours_final(hours, r["instance_id"])})
    if open_:
        fail.append("%d yield instance(s) have no final hours yet (%s): run `yield --status` first"
                    % (len(open_), ", ".join(open_)))
    if stage == "extension":
        if not CELLS_SUPPLY.is_file():
            fail.append("stage extension needs runs/fr1b/cells_supply.json (the supply census), and there is none")
        else:
            out["cells_supply_sha256"] = hashlib.sha256(CELLS_SUPPLY.read_bytes()).hexdigest()
    for e in load_submits() if entries is None else entries:
        if not isinstance(e, dict) or e.get("kind") != "submit" or e.get("stage") not in ("supply", "extension"):
            continue
        if out["verdict_sha256"] is not None and e.get("verdict_sha256") != out["verdict_sha256"]:
            fail.append("runs/fr1b/yield_verdict.json changed: %s --submit %r recorded SHA-256 %r"
                        % (e.get("stage"), e.get("n"), e.get("verdict_sha256")))
        if out["cells_yield_sha256"] is not None and e.get("cells_yield_sha256") != out["cells_yield_sha256"]:
            fail.append("runs/fr1b/cells_yield.json changed: %s --submit %r recorded SHA-256 %r"
                        % (e.get("stage"), e.get("n"), e.get("cells_yield_sha256")))
        if stage == "extension" and e.get("stage") == "extension" and out["cells_supply_sha256"] is not None \
                and e.get("cells_supply_sha256") != out["cells_supply_sha256"]:
            fail.append("runs/fr1b/cells_supply.json changed: extension --submit %r recorded SHA-256 %r"
                        % (e.get("n"), e.get("cells_supply_sha256")))
    return out


def plan_rule_problems(plan, stage, n_runs):
    """plan.json's own copies of the rule's numbers must be the launcher's: "wave_max" 18, an empty "stage_once",
    and the stage's "submits_max" ceil(n/18) + 1. A missing key isn't a refusal."""
    fail = []
    if not isinstance(plan, dict):
        return fail
    if "wave_max" in plan and plan["wave_max"] != WAVE_MAX:
        fail.append("%s wave_max is %r, not %d" % (PLAN_PATH, plan["wave_max"], WAVE_MAX))
    if "stage_once" in plan and plan["stage_once"] != list(STAGE_ONCE):
        fail.append("%s stage_once is %r, not empty" % (PLAN_PATH, plan["stage_once"]))
    st = plan["stages"].get(stage) if isinstance(plan.get("stages"), dict) else None
    if isinstance(st, dict) and "submits_max" in st and st["submits_max"] != max_submits(n_runs):
        fail.append("%s stage %s submits_max is %r, not ceil(%d/%d) + 1 = %d"
                    % (PLAN_PATH, stage, st["submits_max"], n_runs, WAVE_MAX, max_submits(n_runs)))
    return fail


def committed(records, stage, hours):
    """(USD, instance-hours) committed in one stage: per launched instance, the larger of its runs x PLAN_H and its
    measured hours, at its type's list price (an unknown type at the dearest). E1b's rule (e1b_registry.committed)."""
    per = {}
    for r in records:
        if r.get("instance_id") and r.get("stage") == stage:
            per.setdefault(r["instance_id"], []).append(r)
    usd = gpu_h = 0.0
    for iid, v in per.items():
        h = max(len(v) * PLAN_H, float((hours.get(iid) or {}).get("hours") or 0.0))
        usd += h * PRICE.get(v[0].get("instance_type"), max(PRICE.values()))
        gpu_h += h
    return usd, gpu_h


def room(records, stage, hours, ceiling):
    usd, h = committed(records, stage, hours)
    return ceiling[0] - usd, ceiling[1] - h


def budget_guard(stage, todo, recs, note, hours, ceiling):
    """The stage's ceiling (plan.json) against committed spend plus this launch at g6e.xlarge's price."""
    fail = []
    c_usd, c_h = committed(recs, stage, hours)
    n = len(todo)
    add_usd, add_h = n * PLAN_H * TYPES[0][1], n * PLAN_H
    note.append("%s ceiling USD %.2f / %.1f instance-h: committed USD %.2f / %.1f h; this launch USD %.2f / %.1f h "
                "(%d runs x %.3f h x $%.3f/h)" % (stage, ceiling[0], ceiling[1], c_usd, c_h, add_usd, add_h, n, PLAN_H,
                                                 TYPES[0][1]))
    if c_usd + add_usd > ceiling[0] + 1e-9 or c_h + add_h > ceiling[1] + 1e-9:
        fail.append("%s ceiling: committed USD %.2f + this launch USD %.2f > USD %.2f, or %.1f + %.1f h > %.1f"
                    % (stage, c_usd, add_usd, ceiling[0], c_h, add_h, ceiling[1]))
    return fail


def batches(todo, k):
    return [todo[i:i + k] for i in range(0, len(todo), k)]


def backstop_min(n_runs, per_run_min=PER_RUN_MIN):
    return per_run_min * n_runs + BACKSTOP_PAD_MIN


def render(stage, run_ids, workdir="/opt/fr1", result_path=None, per_run_min=PER_RUN_MIN, kill_after_s=KILL_AFTER_S,
           stall_s=STALL_MIN * 60, tick_s=TICK_S, push_s=PUSH_S, backstop=None):
    """The user data of one instance. Every placeholder is used and none is left; ASCII."""
    if not (result_path or RESULT_PATH):
        raise RuntimeError("the template's RESULT_PATH was not found in fr1_job.UV")
    subs = {"__N__": str(len(run_ids)), "__BUCKET_REGION__": BUCKET_REGION, "__WORKDIR__": workdir,
            "__RESULT_PATH__": result_path or RESULT_PATH, "__S3_STAGE__": "s3://%s/%s" % (BUCKET, stage_key(stage)),
            "__RUN_IDS__": " ".join(run_ids),
            "__BACKSTOP_MIN__": str(backstop if backstop is not None else backstop_min(len(run_ids), per_run_min)),
            "__UV_VERSION__": J.UV_VERSION, "__UV_SHA256__": J.UV_WHEEL_SHA256, "__KILL_AFTER_S__": str(kill_after_s),
            "__PER_RUN_MIN__": str(per_run_min), "__RUN_ARGS__": " ".join(J.RUN_ARGS), "__TICK_S__": str(tick_s),
            "__STALL_S__": str(stall_s), "__PUSH_S__": str(push_s)}
    assert set(subs) == set(_UD_KEYS)
    ud = USER_DATA
    for k in _UD_KEYS:
        if k not in ud:
            raise RuntimeError("user-data placeholder %s is unused" % k)
        ud = ud.replace(k, subs[k])
    left = re.findall(r"__[A-Z][A-Z0-9_]*__", ud)
    if left:
        raise RuntimeError("unsubstituted in user data: %s" % ", ".join(sorted(set(left))))
    ud.encode("ascii")
    return ud


# ------------------------------------------------------------------------------------------
# guards (git and local files only; aws_guards() makes the AWS checks)
def import_closure(rev, template=None):
    """Repo files the job imports (E1b's rule, scripts/launch_e1b_aws.py:731-770), from FR-1's template."""
    rc, out = _git("ls-tree", "-r", "--name-only", rev, "flightrecorder/")
    files = set(out.decode().split()) if rc == 0 else set()

    def path_of(mod):
        base = mod.replace(".", "/")
        return next((p for p in (base + ".py", base + "/__init__.py") if p in files), None)

    def imports(tree, mod, is_pkg):
        pkg = mod.split(".") if is_pkg else mod.split(".")[:-1]
        for n in ast.walk(tree):
            if isinstance(n, ast.Import):
                yield from (a.name for a in n.names)
            elif isinstance(n, ast.ImportFrom):
                if n.level:
                    base = pkg[:len(pkg) - n.level + 1] if n.level - 1 <= len(pkg) else []
                    target = ".".join(base + ([n.module] if n.module else []))
                else:
                    target = n.module or ""
                yield target
                yield from (target + "." + a.name for a in n.names)

    found, todo = set(), list(imports(ast.parse(J.UV if template is None else template), "__job__", False))
    while todo:
        mod = todo.pop()
        if not (mod == "flightrecorder" or mod.startswith("flightrecorder.")):
            continue
        parts = mod.split(".")
        for k in range(1, len(parts) + 1):
            sub = ".".join(parts[:k])
            p = path_of(sub)
            if p is None or p in found:
                continue
            found.add(p)
            src = blob(rev, p)
            if src is not None:
                todo.extend(imports(ast.parse(src), sub, p.endswith("__init__.py")))
    return sorted(found)


def e1b_identity_problems(sha):
    """Refusals unless the job at sha is E1b's job plus the FR1 blocks: strip_fr1 of the committed template gives E1b's
    template at E1B_COMMIT, the header is E1b's, and the import closure, the lock and the gate are byte-identical."""
    fail = []
    fr1_src, e1b_src = blob(sha, J.TEMPLATE_PATH), blob(E1B_COMMIT, J.E1B_TEMPLATE_PATH)
    fr1_uv, e1b_uv = template_of(fr1_src or b""), template_of(e1b_src or b"")
    if e1b_uv is None:
        return ["E1b's template is not readable at %s" % E1B_COMMIT[:12]]
    if fr1_uv is None:
        return ["%s has no UV template at %s" % (J.TEMPLATE_PATH, sha[:12])]
    try:
        if J.strip_fr1(fr1_uv) != e1b_uv:
            fail.append("%s at %s without its FR1 blocks is not E1b's template at %s"
                        % (J.TEMPLATE_PATH, sha[:12], E1B_COMMIT[:12]))
    except ValueError as e:
        fail.append("%s at %s: %s" % (J.TEMPLATE_PATH, sha[:12], e))
    if J.header(fr1_uv) != J.header(e1b_uv):
        fail.append("the job's PEP 723 header differs from E1b's, so %s is not its lock" % J.LOCK_PATH)
    for p in sorted(set(import_closure(sha, fr1_uv)) | {J.LOCK_PATH, J.GATE_PATH}):
        a, b = blob(sha, p), blob(E1B_COMMIT, p)
        if a is None or a != b:
            fail.append("%s at %s differs from E1b's main commit %s" % (p, sha[:12], E1B_COMMIT[:12]))
    return fail


def read_plan(sha, override=None):
    """plan.json at sha (or, in a dry run only, the file override) -> dict, or SystemExit."""
    if override:
        data = Path(override).read_bytes()
    else:
        data = blob(sha, PLAN_PATH)
        if data is None:
            raise SystemExit("REFUSE: %s is not committed at %s (the stage's runs come from the commit)"
                             % (PLAN_PATH, sha[:12]))
    try:
        return json.loads(data.decode("utf-8"))
    except ValueError as e:
        raise SystemExit("REFUSE: %s is not JSON: %s" % (override or PLAN_PATH, e))


# ---- the frozen pre-spec at --commit, read as yield_gate.py reads it (a test holds the parsers equal)
def _lf_sha(data):
    """LF SHA-256 of committed bytes (yield_gate._sha_lf reads the working-tree file the same way)."""
    return hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest()


def _prespec_words(data):
    """The words of PRESPEC.sha256's one line that isn't blank or a '#' comment, or [] (yield_gate._prespec_line on
    bytes)."""
    lines = [ln for ln in data.decode("ascii", "replace").splitlines()
             if ln.strip() and not ln.lstrip().startswith("#")]
    return lines[0].split() if len(lines) == 1 else []


def prespec_bound_of(data):
    """The SHA-256 PRESPEC.sha256's bytes bind PRESPEC.md to, or None: yield_gate.prespec_bound_sha on bytes. FR-1's
    format: '#' comment lines, then one line '<sha256>  PRESPEC.md  <UTC time>'."""
    parts = _prespec_words(data)
    if len(parts) >= 2 and parts[1] == "PRESPEC.md" and re.fullmatch(r"[0-9a-f]{64}", parts[0]):
        return parts[0]
    return None


def freeze_day_of(data):
    """The freeze's UTC day from PRESPEC.sha256's bytes, or None: yield_gate.freeze_day on bytes."""
    parts = _prespec_words(data)
    if prespec_bound_of(data) is None or len(parts) < 3:
        return None
    try:
        return datetime.strptime(parts[2], "%Y-%m-%dT%H:%M:%SZ").date()
    except ValueError:
        return None


def section9_of(text, rel):
    """The SHA-256 PRESPEC.md section 9's table gives the file rel, or None (no row, or no 64-hex value yet, as in
    "fill at freeze"): yield_gate.section9_sha."""
    m = re.search(r"(?ms)^## 9\. .*?(?=^## |\Z)", text)
    if m is None:
        return None
    row = re.search(r"(?m)^\|\s*%s\b[^|\n]*\|\s*([0-9a-f]{64})\b" % re.escape(rel), m.group(0))
    return row.group(1) if row else None


def gate_rows_of(data):
    """DEVIATIONS.md's GATE_SHA256 lines in data -> [(sha256, line)]: yield_gate.gate_deviation_rows on bytes. It
    splits lines as yield_gate.deviation_lines() does: at LF only, CRLF read as LF, so a form feed, NEL, U+2028 or a
    lone CR stays inside its line (the main session's decision (a) of 2026-12-18). A line counts only whole, with a
    real date."""
    out = []
    for ln in data.replace(b"\r\n", b"\n").decode("utf-8", "replace").split("\n"):
        ln = ln.rstrip()
        m = GATE_ROW.fullmatch(ln)
        if m is None:
            continue
        try:
            datetime.strptime(m.group(2), "%Y-%m-%d")
        except ValueError:
            continue
        out.append((m.group(1), ln))
    return out


def gate_row_at(sha):
    """(line, problem) for yield_gate.py at commit sha: yield_gate.self_bound() on the blobs there, with today the
    launcher's clock (UTC). line is the one GATE_SHA256 line of DEVIATIONS.md naming the gate's LF SHA-256 when
    section 9 holds another value, else None. problem is why the gate would refuse itself, or None."""
    text = (blob(sha, PRESPEC_PATH) or b"").decode("utf-8", "replace")
    want, g = section9_of(text, GATE_CODE), blob(sha, GATE_CODE)
    if want is None:
        return None, "PRESPEC.md section 9 at %s gives no SHA-256 for %s: the freeze fills it" % (sha[:12], GATE_CODE)
    if g is None:
        return None, "%s is not committed at %s (PRESPEC section 9 binds it)" % (GATE_CODE, sha[:12])
    got = _lf_sha(g)
    if got == want:
        return None, None
    lines = [ln for h, ln in gate_rows_of(blob(sha, DEVIATIONS_PATH) or b"") if h == got]
    if not lines:
        return None, ("%s at %s has LF SHA-256 %s..., not the %s... PRESPEC.md section 9 binds, and no GATE_SHA256 "
                      "line of %s there names it: the gate would refuse every verdict and census"
                      % (GATE_CODE, sha[:12], got[:12], want[:12], DEVIATIONS_PATH))
    if len(lines) > 1:
        return None, ("%s at %s names the gate's LF SHA-256 (%s...) in %d GATE_SHA256 lines, and the gate refuses "
                      "that: one line per change" % (DEVIATIONS_PATH, sha[:12], got[:12], len(lines)))
    day = datetime.strptime(GATE_ROW.fullmatch(lines[0]).group(2), "%Y-%m-%d").date()
    start = freeze_day_of(blob(sha, PRESPEC_SHA_PATH) or b"")
    if start is None:
        return None, ("%s at %s gives no UTC time (YYYY-MM-DDTHH:MM:SSZ), so the gate can't show that the GATE_SHA256 "
                      "line is dated on or after the freeze: %s" % (PRESPEC_SHA_PATH, sha[:12], lines[0]))
    if day < start:
        return None, ("the GATE_SHA256 line of %s at %s is dated %s, before the freeze (%s UTC), and the gate refuses "
                      "that: %s" % (DEVIATIONS_PATH, sha[:12], day, start, lines[0]))
    if day > _now().date():
        return None, ("the GATE_SHA256 line of %s at %s is dated %s, after today (%s UTC), and the gate refuses that: "
                      "%s" % (DEVIATIONS_PATH, sha[:12], day, _now().date(), lines[0]))
    return lines[0], None


def frozen_problems(sha):
    """Refusals unless the frozen files at commit sha pass the check yield_gate.py makes before it reads any result
    (its bound_problems()), on their blobs: PRESPEC.sha256 binds PRESPEC.md's LF SHA-256, every section 9 row holds
    a SHA-256, and each file of BOUND_FILES is at its row. Only yield_gate.py may instead be named by a GATE_SHA256
    line of DEVIATIONS.md (gate_row_at), as in the gate. Git reads only; no AWS call."""
    text_b, bind_b = blob(sha, PRESPEC_PATH), blob(sha, PRESPEC_SHA_PATH)
    if text_b is None:
        return ["%s is not committed at %s: a --submit launches only from a frozen pre-spec" % (PRESPEC_PATH, sha[:12])]
    fail = []
    if bind_b is None:
        fail.append("%s is not committed at %s: a --submit launches only from a frozen pre-spec, and the gate runs "
                    "only on one" % (PRESPEC_SHA_PATH, sha[:12]))
    else:
        want = prespec_bound_of(bind_b)
        if want is None:
            fail.append("%s at %s holds no single '<sha256>  PRESPEC.md' line" % (PRESPEC_SHA_PATH, sha[:12]))
        elif _lf_sha(text_b) != want:
            fail.append("PRESPEC.md's LF SHA-256 at %s (%s...) is not the one PRESPEC.sha256 there binds (%s...): "
                        "that commit's pre-spec isn't the frozen one" % (sha[:12], _lf_sha(text_b)[:12], want[:12]))
    text = text_b.decode("utf-8", "replace")
    for rel in BOUND_FILES:
        if rel == GATE_CODE:
            why = gate_row_at(sha)[1]
            if why:
                fail.append(why)
            continue
        want = section9_of(text, rel)
        if want is None:
            fail.append("PRESPEC.md section 9 at %s gives no SHA-256 for %s: the freeze fills it" % (sha[:12], rel))
            continue
        b = blob(sha, rel)
        if b is None:
            fail.append("%s is not committed at %s (PRESPEC section 9 binds it)" % (rel, sha[:12]))
        elif _lf_sha(b) != want:
            fail.append("%s at %s has LF SHA-256 %s..., not the %s... PRESPEC.md section 9 binds. Only yield_gate.py "
                        "has a deviation route, so the gate would refuse every verdict and census"
                        % (rel, sha[:12], _lf_sha(b)[:12], want[:12]))
    return fail


def earlier_commits(recs, sha):
    """({git_commit: its first launch record} of every launch record, of any stage, whose commit isn't sha, refusals
    for a record with no 40-hex git_commit). The gate's commit_problems reads every record the same way."""
    out, fail = {}, []
    for r in recs:
        if not isinstance(r, dict):
            continue
        c = r.get("git_commit")
        if not (isinstance(c, str) and re.fullmatch(r"[0-9a-f]{40}", c)):
            fail.append("launch record %s has no 40-hex git_commit, and the gate refuses that" % r.get("run_id"))
        elif c != sha:
            out.setdefault(c, r)
    return out, fail


def launch_commit_problems(sha, executed, earlier):
    """Refusals when a file of executed (guards()' set, with each earlier commit's import closure added) has other
    bytes at sha than at an earlier launch record's git_commit. The verdict and each census compare every such file
    with its blob at every covered launch commit, so no working tree could pass both. yield_gate.py is skipped only
    while a GATE_SHA256 line names it at sha (gate_row_at), as the gate's own comparison skips it then.
    earlier: earlier_commits()'s map."""
    fail = []
    skip = bool(earlier) and gate_row_at(sha)[0] is not None
    for c, r in sorted(earlier.items()):
        for p in sorted(set(executed) - ({GATE_CODE} if skip else set())):
            a, b = blob(c, p), blob(sha, p)
            if a is not None and a == b:
                continue
            if a is None:
                what = "is not committed at %s" % c[:12]
            elif b is None:
                what = "is not committed at %s, but is at %s" % (sha[:12], c[:12])
            else:
                what = "has other bytes at %s than at %s" % (sha[:12], c[:12])
            fail.append("%s %s, the git_commit of launch record %s (stage %s). The verdict and every census compare it "
                        "at every launch commit, so runs launched from both could never be scored. Once a run has "
                        "launched, no file the launcher compares can change, except yield_gate.py under a GATE_SHA256 "
                        "line" % (p, what, r.get("run_id"), r.get("stage")))
    return fail


def guards(stage, commit, todo, recs, submit, plan, hours=None, stage_rids=None, entries=None):
    """-> (refusals, notes). Reads git and local files only. stage_rids: the stage's planned run ids (the
    submit rule's n); entries: runs/fr1b/submits.json, read here when None."""
    fail, note = [], []
    if commit is None:
        (fail if submit else note).append("--commit is required with --submit (this dry run checks against HEAD)")
    sha = resolve(commit or "HEAD")
    if sha is None:
        fail.append("commit %r is unknown" % (commit or "HEAD"))
        return fail, note
    note.append("commit %s%s" % (sha, "" if commit else " (HEAD)"))
    closure = import_closure(sha)
    note.append("job import closure at %s: %s" % (sha[:12], ", ".join(closure) or "NONE FOUND"))
    if not closure:
        fail.append("no flightrecorder module of the job's import closure is committed at %s" % sha[:12])
    gate_file = plan.get("gate_file") if isinstance(plan, dict) else None
    if not isinstance(gate_file, str) or not gate_file.startswith("experiments/"):
        fail.append("%s names no gate file under experiments/ ('gate_file')" % PLAN_PATH)
        gate_file = None
    executed = (set(closure) | {J.TEMPLATE_PATH, J.LOCK_PATH, J.GATE_PATH, LAUNCHER, SCREEN_READ, REGISTRY, PLAN_PATH,
                                JOB_MODULE, FR1_LAUNCHER}
                | set(EVENT_FILES) | set(ANALYSIS_FILES) | ({gate_file} if gate_file else set()))
    for p in sorted(executed):
        why = same_as_commit(p, sha)
        if why:
            fail.append("%s %s" % (p, why))
    # FR-1b: the gate compares these files at every launch commit, each with its own import closure, so --commit
    # must hold the same bytes as every earlier launch commit (blobs only), and its frozen files must pass the gate
    earlier, bad = earlier_commits(recs, sha)
    fail += bad
    drift = set(executed)
    for c in sorted(earlier):
        drift |= set(import_closure(c))
    fail += launch_commit_problems(sha, drift, earlier)
    fail += frozen_problems(sha)
    gate_digest = None
    if gate_file:
        g = blob(sha, gate_file)
        if not g:
            fail.append("the gate file %s is not committed at %s" % (gate_file, sha[:12]))
        else:
            gate_digest = hashlib.sha256(g).digest()
            note.append("gate file %s at %s, sha256 %s" % (gate_file, sha[:12], gate_digest.hex()))
    fail += e1b_identity_problems(sha)
    try:
        ceiling = plan_ceiling(plan, stage)
    except SystemExit as e:
        fail.append(str(e).replace("REFUSE: ", ""))
        ceiling = None
    # the author's yes and the stamp decision, read at HEAD (they may be committed after the gate commit)
    if same_as_commit(APPROVALS_PATH, "HEAD"):
        fail.append("%s %s" % (APPROVALS_PATH, same_as_commit(APPROVALS_PATH, "HEAD")))
    raw = blob("HEAD", APPROVALS_PATH)
    try:
        appr = json.loads(raw.decode("utf-8")) if raw is not None else None
    except ValueError:
        appr = None
    if appr is None:
        fail.append("%s is not committed at HEAD as JSON (the stage's yes, its amount and the stamp decision)"
                    % APPROVALS_PATH)
    elif ceiling is not None:
        fail += approvals_problems(appr, stage, ceiling[0], gate_digest, lambda p: blob("HEAD", p))
    # the submit rule in place of FR-1's stage-once rule; hours from the file (a --submit measures them again later)
    hours = R.load_instance_hours(INSTANCE_HOURS) if hours is None else hours
    rids = [rid_of(r) for r in todo] if stage_rids is None else list(stage_rids)
    fail += plan_rule_problems(plan, stage, len(rids))
    fail += submit_problems(stage, load_submits() if entries is None else entries, recs, hours, rids)
    if ceiling is not None:
        fail += budget_guard(stage, todo, recs, note, hours, ceiling)
    return fail, note


def policy_allows(docs, action, arn):
    """An Allow statement covers action on arn and no Deny does (identity policies only; wildcards as fnmatch)."""
    def hits(st, key, value):
        vals = st.get(key, [])
        vals = [vals] if isinstance(vals, str) else vals
        return any(fnmatch.fnmatchcase(value.lower() if key == "Action" else value, v.lower() if key == "Action" else v)
                   for v in vals)
    allow = False
    for doc in docs:
        sts = doc.get("Statement", []) if isinstance(doc, dict) else []
        for st in [sts] if isinstance(sts, dict) else sts:
            if hits(st, "Action", action) and hits(st, "Resource", arn):
                if st.get("Effect") == "Deny":
                    return False
                allow = allow or st.get("Effect") == "Allow"
    return allow


def client_token(seed, region, subnet):
    """RunInstances ClientToken (at most 64 ASCII characters): the first 64 hex digits of SHA-256(seed|region|subnet).
    Deterministic, so a repeated identical request returns the instance already started instead of a second one."""
    return hashlib.sha256(("%s|%s|%s" % (seed, region, subnet)).encode("utf-8")).hexdigest()[:64]


def run_spec(stage, k, region, itype, market, subnet, token=None):
    """RunInstances input for one batch instance (E1b's, with FR-1's tags, and a ClientToken when token is given)."""
    spec = {"ImageId": REGIONS[region]["ami"], "InstanceType": itype, "MinCount": 1, "MaxCount": 1,
            "IamInstanceProfile": {"Name": PROFILE}, "InstanceInitiatedShutdownBehavior": "terminate",
            "BlockDeviceMappings": [{"DeviceName": "/dev/sda1", "Ebs": {
                "VolumeSize": VOLUME_GB, "VolumeType": "gp3", "DeleteOnTermination": True}}],
            "MetadataOptions": {"HttpTokens": "required"},
            "TagSpecifications": [{"ResourceType": "instance", "Tags": [
                {"Key": "Name", "Value": "fr-fr1-%s-%d" % (stage, k)},
                {"Key": "Project", "Value": "flight-recorder-fr1"}, {"Key": "Stage", "Value": stage}]}],
            "SubnetId": subnet}
    if token is not None:
        spec["ClientToken"] = token
    if market == "spot":
        spec["InstanceMarketOptions"] = {"MarketType": "spot", "SpotOptions": {
            "SpotInstanceType": "one-time", "InstanceInterruptionBehavior": "terminate"}}
    return spec


def aws_guards(stage, todo, regions, market):
    """Read-only AWS checks before any spend (the caller is checked first, inside aws()): the instance role reaches the
    stage's prefix, no run of this launch already has a status.json in S3, and a RunInstances --dry-run of the first
    instance is allowed for the caller."""
    fail = []
    try:
        docs = []
        prof = aws(BUCKET_REGION, "iam", "get-instance-profile", "--instance-profile-name", PROFILE)
        for role in [r["RoleName"] for r in prof["InstanceProfile"]["Roles"]]:
            for name in aws(BUCKET_REGION, "iam", "list-role-policies", "--role-name", role)["PolicyNames"]:
                docs.append(aws(BUCKET_REGION, "iam", "get-role-policy", "--role-name", role,
                                "--policy-name", name)["PolicyDocument"])
            for p in aws(BUCKET_REGION, "iam", "list-attached-role-policies", "--role-name", role)["AttachedPolicies"]:
                arn = p["PolicyArn"]
                ver = aws(BUCKET_REGION, "iam", "get-policy", "--policy-arn", arn)["Policy"]["DefaultVersionId"]
                docs.append(aws(BUCKET_REGION, "iam", "get-policy-version", "--policy-arn", arn,
                                "--version-id", ver)["PolicyVersion"]["Document"])
        arn = "arn:aws:s3:::%s/%s/%s/job.py" % (BUCKET, stage_key(stage), rid_of(todo[0]) if todo else "x")
        for action in ("s3:GetObject", "s3:PutObject"):
            if not policy_allows(docs, action, arn):
                fail.append("instance role %s does not allow %s on %s" % (PROFILE, action, arn))
    except (RuntimeError, KeyError, TypeError) as e:
        fail.append("could not read the instance role's policies: %s" % str(e)[:300])
    uri = "s3://%s/%s/" % (BUCKET, stage_key(stage))
    rc, out, err = s3("ls", uri, "--recursive")
    if rc not in (0, 1):
        fail.append("could not list %s: %s" % (uri, err.strip()[-300:]))
    have = {ln.split()[-1] for ln in out.splitlines() if ln.strip()} if rc == 0 else set()
    for row in todo:
        key = "%s/%s/status.json" % (stage_key(stage), rid_of(row))
        if key in have:
            fail.append("%s already exists: this run was launched before" % key)
    region = regions[0]
    tmp = Path(tempfile.mkdtemp(prefix="fr1_dryrun_"))
    try:
        sp = tmp / "spec.json"
        subnet0 = next(iter(REGIONS[region]["subnets"].values()))
        sp.write_text(json.dumps(run_spec(stage, 0, region, TYPES[0][0], market, subnet0,
                                          client_token("fr1-dry-run|%s|%s" % (stage, _utc()), region, subnet0))),
                      encoding="ascii")
        try:
            aws(region, "ec2", "run-instances", "--dry-run", "--cli-input-json", "file://" + sp.as_posix())
            fail.append("RunInstances --dry-run did not answer DryRunOperation")
        except RuntimeError as e:
            if _code(e) != "DryRunOperation":
                fail.append("RunInstances --dry-run in %s refused for the caller: %s" % (region, str(e)[-300:]))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return fail


def live_instances(stages=STAGES, regions=REGION_ORDER):
    """{instance id: (region, state, Stage tag)} of every instance tagged Project=PROJECT_TAG and a Stage in stages
    (every FR-1b stage by default) that is in a LIVE_STATES state, one read-only describe-instances per region (every
    FR-1b region, whatever --region says). RuntimeError from aws() goes to the caller."""
    out = {}
    for region in regions:
        d = aws(region, "ec2", "describe-instances", "--filters", "Name=tag:Project,Values=%s" % PROJECT_TAG,
                "Name=tag:Stage,Values=%s" % ",".join(stages),
                "Name=instance-state-name,Values=%s" % ",".join(LIVE_STATES))
        for res in (d or {}).get("Reservations") or []:
            for i in res.get("Instances") or []:
                tags = {t.get("Key"): t.get("Value") for t in i.get("Tags") or [] if isinstance(t, dict)}
                out[i["InstanceId"]] = (region, i["State"]["Name"], tags.get("Stage"))
    return out


def unrecorded_problems(recs, live):
    """Refusals for live FR-1b instances that no launch record of any stage names: an earlier --submit stopped
    between RunInstances and its launch record, and its lock was deleted before the record was added.
    live: live_instances()."""
    known = {r.get("instance_id") for r in recs if isinstance(r, dict)}
    stray = sorted("%s (%s, %s, Stage=%s)" % (iid, v[0], v[1], v[2]) for iid, v in live.items() if iid not in known)
    if not stray:
        return []
    return ["%d live instance(s) tagged with an FR-1b stage have no launch record in runs/fr1b/launches.json: %s. An "
            "earlier --submit stopped mid-launch, and its lock was deleted before its IN FLIGHT note's steps were "
            "done. Add the launch record of each, or end the instance with the author's leave, before any --submit"
            % (len(stray), ", ".join(stray))]


def settle_info(recs, info, now=None):
    """info (instance_info()) with a "gone" read turned to "unknown" for an instance whose launch record's
    submitted_utc is under GONE_GRACE_H old. EC2 can answer InvalidInstanceID.NotFound for a short time after
    RunInstances, and FR-1's measure_hours() makes final hours from a "gone" read. info itself isn't changed."""
    now = now or _now()
    out = dict(info)
    for r in recs:
        if not isinstance(r, dict) or not r.get("instance_id"):
            continue
        iid = r["instance_id"]
        x, t = out.get(iid), _parse_utc(r.get("submitted_utc"))
        if isinstance(x, dict) and x.get("state") == "gone" and t is not None \
                and now - t < timedelta(hours=GONE_GRACE_H):
            out[iid] = dict(x, state="unknown")
    return out


def fresh_state_problems(stage, srecs, info):
    """Refusals of a later --submit while any instance of the stage's earlier submits reads, fresh from EC2, a state
    other than ENDED's or reads unknown. info: settle_info(srecs, instance_info(srecs)), read at this --submit.
    instance_hours.json can hold final hours for an instance that a NotFound read once made "gone", so this checks
    the state, not the file."""
    bad = []
    for iid in sorted({r["instance_id"] for r in srecs if r.get("instance_id")}):
        state = (info.get(iid) or {}).get("state", "unknown")
        if state not in ENDED:
            bad.append("%s (%s)" % (iid, state))
    if not bad:
        return []
    return ["stage %s: %d instance(s) from its earlier --submit(s) don't read as ended in EC2 now: %s. A later "
            "--submit comes after every one has ended. Wait, run --status, then --submit again"
            % (stage, len(bad), ", ".join(bad))]


# ------------------------------------------------------------------------------------------
# submit
def launch_batch(stage, k, ud_path, tmp, n_runs, room_usd, room_h, regions, market, token_seed=None):
    """One instance through regions x subnets at g6e.xlarge, refusing one whose estimate would cross the ceiling.
    Each attempt carries client_token(token_seed, region, subnet) when token_seed is given.
    -> (instance, region, ami, type, misses)."""
    misses = []
    itype, usd = TYPES[0]
    if n_runs * PLAN_H * usd > room_usd + 1e-9 or n_runs * PLAN_H > room_h + 1e-9:
        return None, None, None, None, ["%s:OverCeiling" % itype]
    for region in regions:
        cfg = REGIONS[region]
        for az, subnet in cfg["subnets"].items():
            sp = tmp / ("batch%d.json" % k)
            tok = client_token(token_seed, region, subnet) if token_seed is not None else None
            sp.write_text(json.dumps(run_spec(stage, k, region, itype, market, subnet, tok)), encoding="ascii")
            try:
                inst = aws(region, "ec2", "run-instances", "--cli-input-json", "file://" + sp.as_posix(),
                           "--user-data", "file://" + ud_path.as_posix())["Instances"][0]
                return inst, region, cfg["ami"], itype, misses
            except RuntimeError as e:
                code = _code(e)
                if code not in CAPACITY_CODES:
                    raise
                misses.append("%s/%s/%s:%s" % (region, itype, az, code))
                if code == "VcpuLimitExceeded":      # a regional quota: no other AZ helps
                    break
    return None, None, None, None, misses


def token_seed(commit, stage, n, rids):
    """The ClientToken seed of one batch: "fr1|<commit>|<stage>|n<n>|<run ids>", n being its submit's number in the
    stage. FR-1's seed had no n, since each FR-1 stage launched once. With n, a later --submit retries a
    capacity-skipped id with fresh tokens; within one --submit each region and subnet keeps one token."""
    return "fr1|%s|%s|n%d|%s" % (commit, stage, n, ",".join(rids))


def launch_record(stage, row, prov, inst, region, ami, itype, market, now, extra=None):
    """FR-1's record, plus extra's submit_sha256, verdict_sha256, cells_yield_sha256 and cells_supply_sha256 (None
    when absent)."""
    arm, task, seed, m, s, k = row
    rid = J.run_id(arm, task, seed, m, s, k)
    rec = {"stage": stage, "run_id": rid, "arm": arm, "task": task, "seed": seed, "spike_mult": m,
           "spike_start": s, "spike_len": k}
    rec.update((f, prov[f]) for f in ("git_commit", "package_sha256", "template_sha256", "lock_sha256", "gate_sha256"))
    rec.update({"instance_id": inst["InstanceId"], "region": region, "ami": ami, "instance_type": itype,
                "market": market, "submitted_utc": now, "s3": prefix(stage, rid), "job_sha256": prov["job_sha256"]})
    rec.update((f, (extra or {}).get(f)) for f in ("submit_sha256", "verdict_sha256", "cells_yield_sha256",
                                                   "cells_supply_sha256"))
    assert tuple(rec) == RECORD_KEYS
    return rec


def submit(stage, todo_batches, baked, regions, market, hours, ceiling, entry=None):
    """Record the --submit in runs/fr1b/submits.json, then launch the batches in order, one instance each. The submit
    rule is checked again first, on the latest files (main() holds runs/fr1b/launch.lock), and the entry is written
    before the first launch, so a --submit that launches nothing is recorded too. entry: {"commit", "stage_run_ids"
    (the stage's planned ids, in plan order), "verdict_sha256", "cells_yield_sha256", "cells_supply_sha256"}; the
    entry also records ceiling, the stage line. Before each batch, runs/fr1b/launches.json is read again: a run some
    other process launched meanwhile is dropped, and the ceiling is checked again. A batch that finds no capacity in
    any region or subnet is left unlaunched and the next batch is still tried; its run ids keep no launch record, so a
    later --submit of the stage can launch them, with fresh ClientTokens (the seed carries the submit's n). A
    ceiling refusal stops the loop. Before RunInstances is called for a batch, runs/fr1b/launch.lock gets the
    batch's IN FLIGHT note (write_lock()), and once the batch's launch records are on disk (_write_json_synced), or
    nothing started, it goes back to its pid line, so a kill in between leaves the note. Any exception or Ctrl+C in
    between keeps the lock and appends why (hold_lock()), or, when the batch's records were already written, puts the
    lock back to its pid line, and goes on up. submit() runs only while the lock exists (main() holds it)."""
    entry = dict(entry or {})
    hours = R.load_instance_hours(INSTANCE_HOURS) if hours is None else hours
    rids_all = [rid_of(r) for b in todo_batches for r in b]
    if len(rids_all) > WAVE_MAX:
        raise SystemExit("REFUSE: a --submit launches at most %d run ids, and this one lists %d"
                         % (WAVE_MAX, len(rids_all)))
    head = lock_head()                  # the pid line acquire_lock() wrote: the lock's content with nothing in flight
    if head is None:
        raise SystemExit("REFUSE: submit() runs only while runs/fr1b/launch.lock is held (main() takes it)")
    stage_rids = list(entry.get("stage_run_ids") or rids_all)
    entries = load_submits()
    fail = submit_problems(stage, entries, load_launches(), hours, stage_rids)
    if fail:
        raise SystemExit("\n".join("REFUSE: %s" % f for f in fail))
    ent = {"kind": "submit", "stage": stage, "n": len(stage_submits(entries, stage)) + 1, "utc": _utc(),
           "commit": entry.get("commit"), "run_ids": rids_all, "stage_run_ids": stage_rids,
           "ceiling_usd": float(ceiling[0]), "ceiling_gpu_h": float(ceiling[1]),
           "verdict_sha256": entry.get("verdict_sha256"), "cells_yield_sha256": entry.get("cells_yield_sha256"),
           "cells_supply_sha256": entry.get("cells_supply_sha256"),
           "prev_sha256": entry_sha256(entries[-1]) if entries else None}
    _write_json_synced(SUBMITS, entries + [ent])        # on disk before the first RunInstances
    extra = {"submit_sha256": entry_sha256(ent), "verdict_sha256": ent["verdict_sha256"],
             "cells_yield_sha256": ent["cells_yield_sha256"], "cells_supply_sha256": ent["cells_supply_sha256"]}
    print("SUBMIT %d of stage %s recorded in runs/fr1b/submits.json: %d run id(s) to try"
          % (ent["n"], stage, len(rids_all)))
    tmp = Path(tempfile.mkdtemp(prefix="fr1_launch_"))
    launched, missed, inflight = 0, [], None
    try:
        for k, batch in enumerate(todo_batches):
            recs = load_launches()
            done = launched_ids(recs)
            meanwhile = [rid_of(r) for r in batch if rid_of(r) in done]
            if meanwhile:
                print("skip (launched meanwhile): %s" % ", ".join(meanwhile))
                batch = [r for r in batch if rid_of(r) not in done]
            if not batch:
                continue
            why = budget_guard(stage, batch, recs, [], hours, ceiling)
            if why:
                print("NOT LAUNCHED batch %d (%d runs): %s" % (k, len(batch), "; ".join(why)))
                print("stopping here: %d of %d batches launched" % (launched, len(todo_batches)))
                break
            room_usd, room_h = room(recs, stage, hours, ceiling)
            rids = [rid_of(r) for r in batch]
            for rid in rids:
                job = baked[rid][0]
                for name in ("job.py", "job.py.lock"):
                    rc, _, err = s3("cp", str(job.parent / name), prefix(stage, rid) + "/" + name)
                    if rc != 0:
                        raise SystemExit("upload failed for %s/%s: %s" % (rid, name, err.strip()[-300:]))
            ud = tmp / ("batch%d.sh" % k)
            with open(ud, "w", encoding="ascii", newline="\n") as f:
                f.write(render(stage, rids))
            seed = token_seed(baked[rids[0]][1].get("git_commit"), stage, ent["n"], rids)
            pending = [launch_record(stage, row, baked[rid][1], {"InstanceId": None}, None, None, TYPES[0][0], market,
                                     None, extra) for row, rid in zip(batch, rids)]
            ahead = {"k": k, "rids": rids, "seed": seed, "records": pending, "instance": None}
            # The note goes to disk before RunInstances: a kill that runs no Python code still leaves it. A note that
            # can't be built or written raises here, before anything is in flight, and main() releases the lock.
            write_lock(head + inflight_note(stage, ent["n"], regions, ahead))
            inflight = ahead
            inst, region, ami, itype, misses = launch_batch(stage, k, ud, tmp, len(batch), room_usd, room_h,
                                                            regions, market, token_seed=seed)
            if inst is not None:
                inflight["instance"] = (inst.get("InstanceId"), region)
            else:
                inflight = None                 # every region and subnet answered a capacity code: nothing started
                write_lock(head)
                print("NOT LAUNCHED batch %d (%d runs): %s" % (k, len(batch), ", ".join(misses)))
                if any(x.endswith(":OverCeiling") for x in misses):
                    print("stopping here: %d of %d batches launched" % (launched, len(todo_batches)))
                    break
                missed.append(k)
                print("    no capacity for batch %d; trying the next batch" % k)
                continue
            now = _utc()
            new = [launch_record(stage, row, baked[rid][1], inst, region, ami, itype, market, now, extra)
                   for row, rid in zip(batch, rids)]
            inflight["records"] = new
            _write_json_synced(LAUNCHES, load_launches() + new)     # on disk before the lock says nothing is in flight
            write_lock(head)                    # the launch records are on disk: nothing is in flight
            inflight = None
            launched += 1
            print("LAUNCHED batch %d on %s %s %s %s (%s): %s" % (k, inst["InstanceId"], region,
                                                               inst.get("Placement", {}).get("AvailabilityZone", "?"),
                                                               itype, market, ", ".join(rids)))
            if misses:
                print("    capacity misses before it: %s" % ", ".join(misses))
    except BaseException as e:
        if inflight is not None:
            if _all_recorded(inflight["rids"]):
                _reset_lock(head)               # the records are on disk: nothing is in flight
            else:
                hold_inflight(stage, ent["n"], regions, inflight, e)
        raise
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    if missed:
        print("NOT LAUNCHED for capacity: batch(es) %s. Their run ids have no launch record, so a later --submit of "
              "stage %s can launch them inside its %d h window (submit rule)." % (", ".join(str(k) for k in missed),
                                                                                stage, WINDOW_H))
    print("%d of %d batches launched; launch records: runs/fr1b/launches.json" % (launched, len(todo_batches)))
    return 0


_LOCK_HOLD = {"note": None}     # set by hold_lock(): main() then leaves runs/fr1b/launch.lock in place


def _write_json_synced(path, obj):
    """_write_json's bytes, on disk before the rename: the tmp file is flushed and os.fsync'd, then os.replace puts it
    in place, and on POSIX the folder is fsync'd too (Python can't fsync a folder on Windows). submit() writes
    runs/fr1b/launches.json with it before the lock goes back to its pid line, and submit() and close_stage() write
    runs/fr1b/submits.json with it. _write_json stays FR-1's."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="ascii", newline="\n") as f:
        f.write(json.dumps(obj, indent=1) + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    if os.name != "nt":
        try:
            fd = os.open(str(path.parent), os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        except OSError:
            pass


def _reset_lock(head):
    """Put runs/fr1b/launch.lock back to its pid line head after a stop that came once the batch's records were on
    disk. A failed write leaves the note, whose first step finds the records and clears it."""
    try:
        write_lock(head)
    except (OSError, ValueError):
        pass


def _all_recorded(rids):
    """True when runs/fr1b/launches.json now holds a launch record with an instance for every run id in rids."""
    try:
        have = launched_ids(load_launches())
    except (Exception, SystemExit):
        return False
    return all(r in have for r in rids)


def batch_tokens(seed, regions):
    """[(region, subnet, ClientToken)] for every region and subnet launch_batch() may try with seed, in its order."""
    return [(region, subnet, client_token(seed, region, subnet)) for region in regions
            for subnet in REGIONS[region]["subnets"].values()]


def inflight_note(stage, n, regions, inflight, err=None):
    """The IN FLIGHT note: what a --submit has in flight between RunInstances and the batch's launch record, and the
    steps that clear the lock. err None: the note submit() writes into the lock before it calls RunInstances, with the
    instance unknown. err an exception: the note hold_inflight() appends when the --submit stopped in between. ASCII."""
    toks = batch_tokens(inflight["seed"], regions)
    iid, where = inflight.get("instance") or (None, None)
    if err is None:
        lines = ["IN FLIGHT %s: --submit %d of stage %s wrote this before it called RunInstances for batch %d. It puts "
                 "the lock back to its pid line once that batch's launch record is written, so if no launcher is "
                 "running, it stopped in between (killed, crashed, or the machine went down)."
                 % (_utc(), n, stage, inflight["k"]),
                 "  why: not known (written ahead, so no code has to run when the launcher stops)"]
    else:
        why = "%s%s" % (type(err).__name__, ": %s" % err if str(err) else "")
        lines = ["IN FLIGHT %s: --submit %d of stage %s stopped after RunInstances was called for batch %d, before its "
                 "launch record was written." % (_utc(), n, stage, inflight["k"]),
                 "  why: %s" % why.replace("\n", " ")[:400]]
    lines += ["  run id(s): %s" % ", ".join(inflight["rids"]),
             ("  instance: %s in %s (RunInstances answered)" % (iid, where)) if iid else
             "  instance: unknown (RunInstances may have started one)",
             "  ClientToken seed: %s" % inflight["seed"],
             "  ClientToken(s) the batch may have used, one per region and subnet:"]
    lines += ["    %s %s %s" % t for t in toks]
    lines += ["  Steps, in order:",
              "  1. Look in runs/fr1b/launches.json first. If it already holds a launch record for every run id above, "
              "the launcher stopped after writing them: add nothing, and delete runs/fr1b/launch.lock.",
              "  2. Otherwise look the instance up (read-only), one command per region:"]
    for region in regions:
        vals = ",".join(t for r, _, t in toks if r == region)
        lines.append("    aws ec2 describe-instances --region %s --filters Name=client-token,Values=%s --profile %s"
                     % (region, vals, caller_profile()))
    lines += ["  3. If an instance is listed, add the launch record(s) below to runs/fr1b/launches.json, with any null "
              "instance_id, region, ami and submitted_utc filled in from that answer.",
              "  4. If none is listed, run the commands again no sooner than %s (GONE_GRACE_H, %g h, after this note), "
              "since EC2 can miss a just-started instance for a while. If one is listed then, do step 3."
              % (_utc(_now() + timedelta(hours=GONE_GRACE_H)), GONE_GRACE_H),
              "  5. If they still list none, look in S3 and CloudTrail too (read-only), since EC2 lists an ended "
              "instance for only about an hour. First one S3 listing per run id:"]
    for rid in inflight["rids"]:
        lines.append("    aws s3 ls %s/ --region %s --profile %s"
                     % (prefix(stage, rid), BUCKET_REGION, caller_profile()))
    since = _utc(_now() - timedelta(hours=TRAIL_SLACK_H))
    lines += ["     A status.json, boot.log, job.log or result.json there means an instance started. job.py and "
              "job.py.lock don't count: the launcher put them there before RunInstances.",
              "     Then one CloudTrail lookup per region: the RunInstances events since %s (TRAIL_SLACK_H, %g h, "
              "before this note, for clock error) that hold one of the ClientTokens above:" % (since, TRAIL_SLACK_H)]
    for region in regions:
        match = " || ".join("contains(CloudTrailEvent, '%s')" % t for r, _, t in toks if r == region)
        lines.append('    aws cloudtrail lookup-events --region %s --lookup-attributes '
                     'AttributeKey=EventName,AttributeValue=RunInstances --start-time %s --profile %s '
                     '--query "Events[?%s]"' % (region, since, caller_profile(), match))
    lines += ["     An event listed there with no errorCode means an instance started: do step 3, with instance_id, "
              "region, ami and submitted_utc from that event (its responseElements, awsRegion, imageId and "
              "eventTime). If only S3 shows a start, keep the lock and take this note to the author: the record "
              "needs the instance id.",
              "     Only when EC2, S3 and CloudTrail all find nothing did none start (GATES.md section 4.7).",
              "  6. Only then delete runs/fr1b/launch.lock: once step 3 added the record(s), or every lookup found "
              "nothing. Until it's gone, every --submit, --close-stage and stage_closed() refuse.",
              "  launch record(s): %s" % json.dumps(inflight["records"], sort_keys=False, separators=(",", ":"))]
    return ("\n".join(lines) + "\n").encode("ascii", "replace").decode("ascii")


def hold_inflight(stage, n, regions, inflight, err):
    """submit()'s handler for an exception or Ctrl+C between RunInstances and the launch record: keep the lock first,
    then append the IN FLIGHT note with why and the instance when RunInstances answered (a short one if
    inflight_note() itself fails, which points to the note above). The note written ahead stays above it, since
    RunInstances runs only after it is written."""
    _LOCK_HOLD["note"] = "IN FLIGHT\n"
    try:
        note = inflight_note(stage, n, regions, inflight, err)
    except Exception as e2:
        note = ("IN FLIGHT %s: --submit %s of stage %s stopped mid-launch (%s), and its full note failed (%s). run "
                "id(s): %s. Follow the steps of the note above, written before RunInstances, and delete this file "
                "only as they say.\n"
                % (_utc(), n, stage, type(err).__name__, type(e2).__name__, ", ".join(inflight.get("rids") or [])))
    hold_lock(note)


def hold_lock(note):
    """Keep runs/fr1b/launch.lock after a --submit stopped mid-launch: tell main() not to delete it, append note to
    it (flushed to disk), and print note. Appending never touches the note written ahead, and a failed append still
    keeps the lock."""
    _LOCK_HOLD["note"] = note
    try:
        with open(LOCK, "a", encoding="ascii", newline="\n") as f:
            f.write(note)
            f.flush()
            os.fsync(f.fileno())
    except (OSError, ValueError) as e:
        print("could not append the IN FLIGHT note to runs/fr1b/launch.lock (%s); the lock stays all the same, with "
              "the note written before RunInstances" % e)
    print("\n" + note + "runs/fr1b/launch.lock kept.", flush=True)


def lock_head():
    """The first line of runs/fr1b/launch.lock, the pid line acquire_lock() wrote, with its LF; None when there's no
    lock or it's empty. While no batch is in flight the lock holds this line only."""
    try:
        first = LOCK.read_text(encoding="ascii", errors="replace").splitlines()[:1]
    except OSError:
        return None
    return first[0] + "\n" if first and first[0].strip() else None


def lock_is_bare():
    """True when runs/fr1b/launch.lock says nothing is in flight: it's empty, or its one line is acquire_lock()'s pid
    line. A note written ahead of RunInstances, or appended by hold_lock(), makes it not bare, and so does a lock that
    can't be read. main() deletes the lock only when this is True."""
    try:
        text = LOCK.read_text(encoding="ascii", errors="replace")
    except OSError:
        return False
    lines = text.splitlines()
    return not text.strip() or (len(lines) == 1 and lines[0].startswith("pid "))


def write_lock(text):
    """Set runs/fr1b/launch.lock's content to text, in place, and flush it to disk (os.fsync), so the file says the
    same after a kill, a crash or a lost machine. submit() calls it with the pid line plus a batch's IN FLIGHT note
    before RunInstances, and with the pid line alone once that batch's launch records are on disk. A stop between
    the truncation and the write leaves the file empty, which means nothing was in flight, since the note goes in
    before RunInstances and the reset comes after the records. ASCII."""
    with open(LOCK, "w", encoding="ascii", newline="\n") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())


def acquire_lock():
    """runs/fr1b/launch.lock, created exclusively: one --submit or --close-stage at a time. The refusal shows what the
    lock holds, an IN FLIGHT note included."""
    LOCK.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(str(LOCK), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        try:
            held = LOCK.read_text(encoding="ascii", errors="replace").rstrip("\n")
        except OSError as e:
            held = "(unreadable: %s)" % e
        raise SystemExit("REFUSE: runs/fr1b/launch.lock exists: another launch_fr1b_aws.py --submit or --close-stage "
                         "is running, or one stopped. The file holds:\n%s\nIf it has an IN FLIGHT note, follow its "
                         "steps before you delete it, even if no launcher is running: a --submit writes the note "
                         "before RunInstances, so a killed one leaves it. If the file is empty or holds only its pid "
                         "line, nothing was in flight: once no launcher is running, delete the file and run this "
                         "again. A --submit still refuses a live instance of any FR-1b stage that has no launch "
                         "record." % (held or "(nothing: the file is empty)"))
    with os.fdopen(fd, "w", encoding="ascii", newline="\n") as f:
        f.write("pid %d, since %s\n" % (os.getpid(), _utc()))
    return True


def release_lock():
    try:
        LOCK.unlink()
    except FileNotFoundError:
        pass


# ------------------------------------------------------------------------------------------
# status, collect, audit trail (E1b's, scripts/launch_e1b_aws.py:1131-1407, as FR-1 has them, with FR-1b's paths)
_GMT = re.compile(r"\((\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}) GMT\)")


def _parse_utc(s):
    try:
        d = datetime.fromisoformat(str(s).strip().replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return None
    return d if d.tzinfo else d.replace(tzinfo=timezone.utc)


def instance_info(recs):
    """instance id -> {"state", "launch", "end"}, one describe call per instance."""
    out = {}
    for iid, region in sorted({(r["instance_id"], r.get("region", BUCKET_REGION)) for r in recs}):
        info = {"state": "unknown", "launch": None, "end": None}
        try:
            d = aws(region, "ec2", "describe-instances", "--instance-ids", iid)
            if d is not None and d.get("Reservations") == []:
                info["state"] = "gone"
                out[iid] = info
                continue
            i = d["Reservations"][0]["Instances"][0]
            info["state"] = i["State"]["Name"]
            info["launch"] = _parse_utc(i.get("LaunchTime"))
            m = _GMT.search(i.get("StateTransitionReason") or "")
            if m and info["state"] in ENDED:
                info["end"] = datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
        except RuntimeError as e:
            info["state"] = "gone" if _code(e) == "InvalidInstanceID.NotFound" else "unknown"
        except (KeyError, IndexError, TypeError, ValueError):
            info["state"] = "unknown"
        out[iid] = info
    return out


def measure_hours(recs, info, prev, now=None):
    """{instance_id: {"hours", "final"}} (E1b's rule, scripts/launch_e1b_aws.py:1177-1212)."""
    now = now or datetime.now(timezone.utc)
    runs = {}
    for r in recs:
        if r.get("instance_id"):
            runs.setdefault(r["instance_id"], []).append(r)
    out = {}
    for iid, rs in runs.items():
        old = prev.get(iid) if isinstance(prev.get(iid), dict) else None
        x = info.get(iid)
        if old and old.get("final"):
            out[iid] = old
            continue
        if x is None or x["state"] == "unknown":
            if old:
                out[iid] = old
            continue
        launch = x["launch"] or min((t for t in (_parse_utc(r.get("submitted_utc")) for r in rs) if t), default=None)
        if launch is None:
            continue
        if x["end"] is not None:
            h, final = (x["end"] - launch).total_seconds() / 3600.0, True
        elif x["state"] in ENDED:
            cap = (backstop_min(len(rs)) + BOOT_SLACK_MIN) / 60.0
            h = max(min((now - launch).total_seconds() / 3600.0, cap), float((old or {}).get("hours") or 0.0))
            final = True
        else:
            h, final = (now - launch).total_seconds() / 3600.0, False
        out[iid] = {"hours": round(max(h, 0.0), 4), "final": final}
    return out


def record_hours(recs, info=None):
    """Measure the instances of recs and merge them into runs/fr1b/instance_hours.json with
    e1b_registry.update_instance_hours (one writer: lock file, read-merge-write, atomic replace), then record in
    runs/fr1b/instance_hours_source.json where each newly final value came from (hours_sources). A "gone" read
    under GONE_GRACE_H after an instance's launch counts as "unknown" (settle_info), so it makes no final hours."""
    if not recs:
        return R.load_instance_hours(INSTANCE_HOURS)
    info = settle_info(recs, instance_info(recs) if info is None else info)
    before = R.load_instance_hours(INSTANCE_HOURS)
    merged = R.update_instance_hours(lambda prev: measure_hours(recs, info, prev), INSTANCE_HOURS)
    old = load_hours_source()
    new = hours_sources(recs, info, before, merged, old)
    if new != old:
        _write_json(HOURS_SOURCE, new)
    return merged


def load_hours_source():
    if not HOURS_SOURCE.exists():
        return {}
    d = json.loads(HOURS_SOURCE.read_text(encoding="utf-8"))
    if not isinstance(d, dict):
        raise SystemExit("REFUSE: runs/fr1b/instance_hours_source.json is not a JSON object")
    return d


def hours_sources(recs, info, before, merged, old):
    """old with an entry added for each instance of recs whose hours are final in merged and that has no entry yet
    (the first entry is never changed): {"source": "end", "hours"} when measure_hours took the hours from a parsed
    end time; {"source": "bound", "hours", "lower_hours"} when the instance was ended with no end time (E1b's bound,
    an upper bound), lower_hours being the last running measurement (a lower bound; 0 if none); {"source":
    "unknown", "hours"} when the hours were already final before this measurement but no entry was kept."""
    out = dict(old)
    for iid in sorted({r["instance_id"] for r in recs if r.get("instance_id")}):
        e = merged.get(iid)
        if iid in out or not isinstance(e, dict) or not e.get("final"):
            continue
        b = before.get(iid) if isinstance(before.get(iid), dict) else None
        x = info.get(iid) or {}
        if b is not None and b.get("final"):
            out[iid] = {"source": "unknown", "hours": e["hours"]}
        elif x.get("end") is not None:
            out[iid] = {"source": "end", "hours": e["hours"]}
        elif x.get("state") in ENDED:
            out[iid] = {"source": "bound", "hours": e["hours"],
                        "lower_hours": round(float((b or {}).get("hours") or 0.0), 4)}
        else:
            out[iid] = {"source": "unknown", "hours": e["hours"]}
    return out


def read_status(rec):
    """The run's status.json from S3 -> {run_id, step, rc, ts}, None when absent, or "malformed"."""
    rc, out, _ = s3("cp", rec["s3"] + "/status.json", "-")
    if rc != 0 or not out.strip():
        return None
    try:
        d = json.loads(out)
    except ValueError:
        return "malformed"
    if not isinstance(d, dict) or d.get("run_id") != rec["run_id"]:
        return "malformed"
    st = {k: d.get(k) for k in ("run_id", "step", "rc", "ts")}
    if not (st["step"] is None or type(st["step"]) is int) or not (st["rc"] is None or type(st["rc"]) in (int, str)):
        return "malformed"
    return st


def status_rows(stage):
    recs = stage_records(stage)
    info = settle_info(recs, instance_info(recs))   # FR-1b: the settled state record_hours() uses (a BUILD CHOICE)
    hours = record_hours(recs, info)
    rows = []
    for r in recs:
        st = read_status(r)
        st = st if isinstance(st, dict) else {"step": None, "rc": None, "ts": None, "malformed": st == "malformed"}
        state = info.get(r["instance_id"], {}).get("state", "unknown")
        final = st["rc"] is not None
        rows.append({"run_id": r["run_id"], "instance_id": r["instance_id"], "region": r.get("region"),
                     "state": state, "step": st["step"], "rc": st["rc"], "ts": st["ts"], "final": final,
                     "lost": (not final) and state in DOWN, "malformed": bool(st.get("malformed")),
                     "hours": hours.get(r["instance_id"])})
    return rows


def summary(rows):
    ok = sum(1 for r in rows if r["final"] and r["rc"] == 0)
    failed = sum(1 for r in rows if r["final"] and r["rc"] != 0)
    lost = sum(1 for r in rows if r["lost"])
    return ("%d launched: finished rc=0 %d, finished rc!=0 %d, lost (instance down, no rc) %d, still running or "
            "queued %d" % (len(rows), ok, failed, lost, len(rows) - ok - failed - lost))


def print_status(stage):
    rows = status_rows(stage)
    if not rows:
        print("no launched run in stage %s (runs/fr1b/launches.json)" % stage)
        return 0
    print("%-46s %-20s %-13s %-9s %-12s %s" % ("run", "instance", "state", "step", "rc", "ts"))
    for r in rows:
        step = "-" if r["step"] is None else "%d/%s" % (r["step"] + 1, J_STEPS)
        rc = "LOST" if r["lost"] else ("-" if r["rc"] is None else str(r["rc"]))
        bad = "  (status.json malformed)" if r["malformed"] else ""
        print("%-46s %-20s %-13s %-9s %-12s %s%s" % (r["run_id"], r["instance_id"], r["state"], step, rc,
                                                     r["ts"] or "-", bad))
    print(summary(rows))
    src = load_hours_source()
    iids = sorted({r["instance_id"] for r in rows})
    fin = [i for i in iids if isinstance(rows_hours(rows, i), dict) and rows_hours(rows, i).get("final")]
    kinds = [(src.get(i) or {}).get("source", "unknown") for i in fin]
    print("instance hours: %d of %d final (from a parsed end time %d, from the bound %d, unknown %d). Keep running "
          "--status every 15 min or less until all are final from a parsed end time." % (
              len(fin), len(iids), kinds.count("end"), kinds.count("bound"), len(kinds) - kinds.count("end")
              - kinds.count("bound")))
    return 0


def rows_hours(rows, iid):
    return next((r["hours"] for r in rows if r["instance_id"] == iid), None)


def _download(uri, dest):
    rc, _, _ = s3("cp", uri, str(dest))
    return rc == 0 and Path(dest).is_file()


def manifest_name(path, f):
    """A collected file's name in MANIFEST.sha256 (path): its path under the manifest's folder, with "/". A result
    file is <run_id>.json, FR-1's name; a job.log is logs/<run_id>.log; a status copy is status/<run_id>.json."""
    return Path(f).resolve().relative_to(Path(path).resolve().parent).as_posix()


def read_manifest(path):
    """{name: sha256} of MANIFEST.sha256 (path), {} when it's absent."""
    lines = {}
    if Path(path).exists():
        for ln in Path(path).read_text(encoding="ascii").splitlines():
            if ln.strip():
                h, name = ln.split("  ", 1)
                lines[name] = h
    return lines


def write_manifest(path, files):
    """`<sha256>  <name>` per collected file (manifest_name: result files, job.logs and status copies), sorted, LF;
    a line already present must still hold."""
    lines = read_manifest(path)
    for f in files:
        name = manifest_name(path, f)
        h = hashlib.sha256(Path(f).read_bytes()).hexdigest()
        if lines.get(name, h) != h:
            raise SystemExit("REFUSE: %s changed since %s recorded it" % (name, path.name))
        lines[name] = h
    with open(path, "w", encoding="ascii", newline="\n") as fh:
        fh.write("".join("%s  %s\n" % (lines[n], n) for n in sorted(lines)))


def lost_status(rid, s3_copy, state, now=None):
    """The status copy --collect writes for a run --status marks lost (its instance went down with no rc) once its
    instance has final hours: S3's step and ts when S3 held a status.json of the run, rc LOST_RC, and a note saying
    where the rc came from. Nothing writes a run's status.json after its instance has ended, so the rc is final."""
    d = s3_copy if isinstance(s3_copy, dict) and s3_copy.get("run_id") == rid else {}
    return {"run_id": rid, "step": d.get("step") if type(d.get("step")) is int else None, "rc": LOST_RC,
            "ts": d.get("ts"), "lost": {"instance_state": state, "s3_status_json": "present" if d else "missing",
                                        "written_by": "launch_fr1b_aws.py --collect", "written_utc": _utc(now)}}


def _read_json_or_none(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


COLLECT_NAMES = ("result.json", "job.log", "boot.log", "status.json")    # a run's files --collect takes, in order


def s3_listing(stage):
    """Every object key under the stage's S3 prefix, from one read-only `s3 ls --recursive` (aws_guards()'s call),
    or SystemExit when the listing fails. An empty prefix lists nothing (rc 1)."""
    uri = "s3://%s/%s/" % (BUCKET, stage_key(stage))
    rc, out, err = s3("ls", uri, "--recursive")
    if rc not in (0, 1):
        raise SystemExit("REFUSE: --collect could not list %s: %s" % (uri, (err or "").strip()[-300:]))
    return {ln.split()[-1] for ln in (out or "").splitlines() if ln.strip()} if rc == 0 else set()


def _json_bytes(obj):
    """The bytes _write_json(path, obj) writes, so a file can be checked before it's written."""
    return (json.dumps(obj, indent=1) + "\n").encode("ascii")


def collect(stage):
    """Refuses until every launched run of the stage is final or lost; then downloads result.json, job.log,
    status.json and boot.log to runs/fr1b/<stage>/ and writes MANIFEST.sha256. Prints names and ok/missing only.
    A status copy is written only when it holds a final rc: S3's status.json of a run --status read as final, or
    lost_status() (rc LOST_RC) for a lost run whose instance has final hours, written once and then left as it is. A
    lost run whose hours aren't final yet gets no status copy, so its stage stays open.
    The stage's S3 prefix is listed first (s3_listing). A run with a file that is listed there but failed to
    download, or whose status.json isn't a status of that run, gets nothing copied, so it keeps no final rc and its
    stage stays open; --collect then refuses and writes no manifest. Every status copy carries "s3_result_json" and
    "s3_job_log", each "present" when S3 lists the run's result.json or job.log, else "absent". MANIFEST.sha256 lists
    each collected result file, job.log and status copy (manifest_name). A result file that differs from S3's, or a
    job.log or status copy the manifest lists with other bytes, is left as it is, and --collect refuses."""
    rows = status_rows(stage)
    if not rows:
        raise SystemExit("REFUSE: no launched run in stage %s" % stage)
    waiting = [r for r in rows if not (r["final"] or r["lost"])]
    if waiting:
        raise SystemExit("REFUSE: %d of %d launched runs of %s have no final rc yet; no result or log is read before "
                         "every run has one" % (len(waiting), len(rows), stage))
    have = s3_listing(stage)
    unlisted = [r["run_id"] for r in rows
                if r["final"] and "%s/%s/status.json" % (stage_key(stage), r["run_id"]) not in have]
    if unlisted:
        raise SystemExit("REFUSE: the listing of s3://%s/%s/ lacks the status.json --status just read for %s. The "
                         "listing is incomplete, so a failed download can't be told from a file S3 doesn't have. "
                         "Nothing was copied; run --collect again" % (BUCKET, stage_key(stage), ", ".join(unlisted)))
    sdir = result_dir(stage)
    mpath = sdir / "MANIFEST.sha256"
    for d in (sdir, sdir / "logs", sdir / "status"):
        d.mkdir(parents=True, exist_ok=True)
    recorded = read_manifest(mpath)

    def clash(dest, data):
        """True when MANIFEST.sha256 lists dest with a SHA-256 other than data's: dest is then left as it is."""
        h = recorded.get(manifest_name(mpath, dest))
        return h is not None and h != hashlib.sha256(data).hexdigest()

    tmp = Path(tempfile.mkdtemp(prefix="fr1_collect_"))
    conflicts, collected, failed = [], [], []
    try:
        for r in rows:
            rid, uri = r["run_id"], prefix(stage, r["run_id"])
            lost_final = bool(r["lost"]) and hours_final({r["instance_id"]: r["hours"]}, r["instance_id"])
            listed = {n for n in COLLECT_NAMES if "%s/%s/%s" % (stage_key(stage), rid, n) in have}
            dests = {"result.json": sdir / (rid + ".json"), "job.log": sdir / "logs" / (rid + ".log"),
                     "boot.log": sdir / "logs" / (rid + ".boot.log"), "status.json": sdir / "status" / (rid + ".json")}
            tmps = {n: tmp / ("%s.%s" % (rid, n)) for n in COLLECT_NAMES}
            got = {n: _download(uri + "/" + n, tmps[n]) for n in COLLECT_NAMES}
            st_s3 = _read_json_or_none(tmps["status.json"]) if got["status.json"] else None
            st_ok = isinstance(st_s3, dict) and st_s3.get("run_id") == rid
            bad = ["%s listed in S3 but not downloaded" % n for n in COLLECT_NAMES if n in listed and not got[n]]
            if got["status.json"] and not st_ok and not r["lost"]:
                bad.append("status.json is not a status of this run")
            why = ("LOST: instance %s, rc %s" % (r["state"], LOST_RC) if lost_final else
                   "LOST: instance %s, no final rc or hours yet" % r["state"] if r["lost"] else "rc=%s" % r["rc"])
            if bad:
                failed.append("%s (%s)" % (rid, "; ".join(bad)))
                print("%-46s %-28s FAILED: %s; nothing of this run copied" % (rid, why, "; ".join(bad)))
                continue
            result_s3 = "present" if "result.json" in listed or got["result.json"] else "absent"
            log_s3 = "present" if "job.log" in listed or got["job.log"] else "absent"
            if got["result.json"]:
                dest = dests["result.json"]
                if dest.exists() and dest.read_bytes() != tmps["result.json"].read_bytes():
                    conflicts.append(manifest_name(mpath, dest))
                    got["result.json"] = "CONFLICT"
                else:
                    collected.append(dest)
                    shutil.copyfile(tmps["result.json"], dest)
            if got["job.log"]:
                if clash(dests["job.log"], tmps["job.log"].read_bytes()):
                    conflicts.append(manifest_name(mpath, dests["job.log"]))
                    got["job.log"] = "CONFLICT"
                else:
                    shutil.copyfile(tmps["job.log"], dests["job.log"])
                    collected.append(dests["job.log"])
            if got["boot.log"]:
                shutil.copyfile(tmps["boot.log"], dests["boot.log"])
            copy = None
            if lost_final:
                if collected_rc(stage, rid) != LOST_RC:
                    copy = dict(lost_status(rid, st_s3, r["state"]), s3_result_json=result_s3, s3_job_log=log_s3)
                got["status.json"] = "rc %s" % LOST_RC
            elif got["status.json"] and st_ok and st_s3.get("rc") is not None:
                copy = dict(st_s3, s3_result_json=result_s3, s3_job_log=log_s3)
            elif got["status.json"]:                          # a lost run whose hours aren't final: stays open
                got["status.json"] = "no final rc, not copied" if st_ok else "malformed, not copied"
            if copy is not None:
                if clash(dests["status.json"], _json_bytes(copy)):
                    conflicts.append(manifest_name(mpath, dests["status.json"]))
                    got["status.json"] = "CONFLICT"
                else:
                    _write_json(dests["status.json"], copy)
            if collected_rc(stage, rid) is not None:              # every status copy holds a final rc
                collected.append(dests["status.json"])
            print("%-46s %-28s %s" % (rid, why, "  ".join("%s %s" % (n, {True: "ok", False: "missing"}.get(v, v))
                                                         for n, v in got.items())))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    fail = []
    if failed:
        fail.append("run(s) with a file --collect couldn't take: %s. Nothing of those runs was copied, so they have no "
                    "final rc and stage %s stays open. No manifest was written; run --collect again"
                    % (", ".join(failed), stage))
    if conflicts:
        fail.append("collected file(s) differ from S3's, or from what runs/fr1b/%s/MANIFEST.sha256 recorded, and were "
                    "left unchanged: %s" % (stage, ", ".join(conflicts)))
    if fail:
        raise SystemExit("\n".join("REFUSE: %s" % f for f in fail))
    write_manifest(mpath, collected)
    names = [manifest_name(mpath, f) for f in collected]
    n_log, n_status = sum(n.startswith("logs/") for n in names), sum(n.startswith("status/") for n in names)
    print("%d result file(s), %d job.log(s) and %d status copies in runs/fr1b/%s; manifest "
          "runs/fr1b/%s/MANIFEST.sha256" % (len(names) - n_log - n_status, n_log, n_status, stage, stage))
    print(summary(rows))
    open_lost = [r["run_id"] for r in rows if r["lost"] and not hours_final({r["instance_id"]: r["hours"]},
                                                                            r["instance_id"])]
    if open_lost:
        print("lost run(s) whose instance hours aren't final yet: %s. Run --status, then --collect again; until then "
              "stage %s isn't closed" % (", ".join(open_lost), stage))
    return 0


def audit_trail(stage):
    """CloudTrail events of every recorded instance of the stage (read-only): raw to the gitignored
    paper/freeze/fr1b_<stage>/cloudtrail.json, a redacted copy to runs/fr1b/audit/<stage>_cloudtrail.json."""
    recs = stage_records(stage)
    if not recs:
        raise SystemExit("no launched run in stage %s" % stage)
    raw_rel, red_rel = AUDIT_RAW % stage, AUDIT_REDACTED % stage
    rc, _ = _git("check-ignore", "-q", raw_rel)
    if rc != 0:
        raise SystemExit("REFUSE: %s is not ignored by git; the raw CloudTrail events hold the caller's identity" % raw_rel)
    exported = _utc()
    raw = {"exported_utc": exported, "stage": stage, "instances": {}}
    red = {"exported_utc": exported, "stage": stage, "fields": list(AUDIT_KEYS), "earliest_run_instances": None,
           "instances": {}}
    first = None
    for iid, region in sorted({(r["instance_id"], r.get("region", BUCKET_REGION)) for r in recs}):
        d = aws(region, "cloudtrail", "lookup-events", "--lookup-attributes",
                "AttributeKey=ResourceName,AttributeValue=" + iid)
        ev = (d or {}).get("Events", [])
        runs = sorted(r["run_id"] for r in recs if r["instance_id"] == iid)
        raw["instances"][iid] = {"region": region, "runs": runs, "events": ev}
        red["instances"][iid] = {"region": region, "runs": runs,
                                 "events": [{k: e[k] for k in AUDIT_KEYS if k in e} for e in ev]}
        for e in ev:
            t = _parse_utc(e.get("EventTime")) if e.get("EventName") == "RunInstances" else None
            if t is not None and (first is None or t < first[0]):
                first = (t, str(e["EventTime"]))
        print("%-20s %-9s %d event(s)" % (iid, region, len(ev)))
    red["earliest_run_instances"] = first[1] if first else None
    _write_json(ROOT / raw_rel, raw)
    _write_json(ROOT / red_rel, red)
    print("wrote %s (raw, gitignored) and %s (redacted)" % (raw_rel, red_rel))
    return 0


# ------------------------------------------------------------------------------------------
def _integer(opts, name, default, lo):
    try:
        v = int(opts.get(name, default))
    except ValueError:
        v = lo - 1
    if v < lo:
        raise SystemExit("%s must be an integer >= %d" % (name, lo))
    return v


KNOWN = {"--submit", "--commit", "--status", "--collect", "--audit-trail", "--spot", "--region", "--runs-per-instance",
         "--max-runs", "--show-userdata", "--plan", "--allow-root", "--close-stage", "--words"}
VALUED = ("--commit", "--region", "--runs-per-instance", "--max-runs", "--plan", "--words")
FLAGS = ("--submit", "--status", "--collect", "--audit-trail", "--spot", "--show-userdata", "--allow-root",
         "--close-stage")
SPOT_REFUSAL = ("--spot with --submit: every FR-1b --submit launches on demand. The only approval, the yield yes, "
                "names one g6e.xlarge on demand per run (approvals.json), and a spot interruption makes a lost run")


def parse_args(argv):
    """-> (stage, opts), or SystemExit on a usage error."""
    opts = {a.split("=", 1)[0]: (a.split("=", 1)[1] if "=" in a else True) for a in argv if a.startswith("--")}
    pos = [a for a in argv if not a.startswith("--")]
    if len(pos) != 1 or pos[0] not in STAGES or set(opts) - KNOWN:
        raise SystemExit("usage: python experiments/fr1b_benign_degrade/launch_fr1b_aws.py {%s} [options]; unknown: %s"
                         % ("|".join(STAGES), ", ".join(sorted(set(opts) - KNOWN)) or pos[1:] or "-"))
    bad = [o for o in opts if (o in VALUED) != isinstance(opts[o], str) or (o in FLAGS and opts[o] is not True)]
    if bad:
        raise SystemExit("option(s) %s: give %s as --name=value and the others without a value"
                         % (", ".join(bad), ", ".join(VALUED)))
    if "--plan" in opts and "--submit" in opts:
        raise SystemExit("--plan is for a dry run only; --submit reads plan.json at --commit")
    if "--spot" in opts and "--submit" in opts:
        raise SystemExit("REFUSE: %s" % SPOT_REFUSAL)
    if "--max-runs" in opts and pos[0] in STAGE_ONCE:
        raise SystemExit("--max-runs is refused for %s: it launches once, whole" % pos[0])
    if "--close-stage" in opts and set(opts) - {"--close-stage", "--words", "--commit"}:
        raise SystemExit("--close-stage takes only --words='YYYY-MM-DD \"<his words>\"' and --commit=<sha>")
    if "--words" in opts and "--close-stage" not in opts:
        raise SystemExit("--words goes with --close-stage only")
    return pos[0], opts


def main(argv):
    stage, opts = parse_args(argv)
    if "--close-stage" in opts:
        acquire_lock()
        try:
            return close_stage(stage, opts.get("--words"), opts.get("--commit"))
        finally:
            release_lock()
    _CALLER["allow_root"], _CALLER["root_refusal"] = False, None
    if "--allow-root" in opts:
        why = root_consent_problem()
        if why and any(o in opts for o in ("--submit", "--status", "--collect", "--audit-trail")):
            raise SystemExit("REFUSE: --allow-root: " + why)
        _CALLER["allow_root"], _CALLER["root_refusal"] = why is None, why
    if "--status" in opts:
        return print_status(stage)
    if "--collect" in opts:
        return collect(stage)
    if "--audit-trail" in opts:
        return audit_trail(stage)
    if "--submit" not in opts:
        return launch(stage, opts)
    _LOCK_HOLD["note"] = None
    acquire_lock()
    try:
        return launch(stage, opts)
    finally:
        # The file is the record of what's in flight: a note in it (written ahead of RunInstances, or appended by
        # hold_lock()) keeps it, even when a second Ctrl+C left _LOCK_HOLD unset
        if _LOCK_HOLD["note"] is None:
            if lock_is_bare():
                release_lock()
            elif LOCK.exists():
                print("runs/fr1b/launch.lock kept: it holds an IN FLIGHT note. Follow its steps before you delete it.",
                      flush=True)


def launch(stage, opts):
    """The dry run (no AWS call), or with --submit the launch (main() holds runs/fr1b/launch.lock around it)."""
    submitting = "--submit" in opts
    commit = opts.get("--commit")
    regions = [opts["--region"]] if "--region" in opts else list(REGION_ORDER)
    if any(r not in REGIONS for r in regions):
        raise SystemExit("--region must be one of %s" % ", ".join(REGIONS))
    market = "spot" if "--spot" in opts else "ondemand"
    k = _integer(opts, "--runs-per-instance", RUNS_PER_INSTANCE[stage], 1)
    if k != 1:
        raise SystemExit("REFUSE: --runs-per-instance=%d: FR-1b runs one run per instance (PRESPEC section 8)" % k)
    sha = resolve(commit or "HEAD")
    if sha is None:
        raise SystemExit("REFUSE: commit %r is unknown" % (commit or "HEAD"))
    plan = read_plan(sha, opts.get("--plan"))
    gate = stage_inputs(stage)                  # supply and extension: c* from the yield verdict, and their SHA-256
    if gate["fail"]:
        raise SystemExit("\n".join("REFUSE: %s" % f for f in gate["fail"]))
    rows = plan_rows(plan, stage, gate["cstar"])
    stage_rids = [rid_of(r) for r in rows]
    recs = load_launches()
    entries = load_submits()
    done = launched_ids(recs)
    for r in rows:
        if rid_of(r) in done:
            print("skip (already launched): %s" % rid_of(r))
    todo = next_wave(rows, recs)                # plan order, no launch record, at most WAVE_MAX
    if "--max-runs" in opts:
        todo = todo[:_integer(opts, "--max-runs", 0, 1)]
    todo_batches = batches(todo, k)
    print("FR-1b %s%s: %d planned run(s) from %s%s, %d to launch in %d instance(s) of up to %d, %s, regions %s"
          % (stage, " (supplied condition %s)" % gate["cstar"] if gate["cstar"] else "", len(rows),
             PLAN_PATH if not opts.get("--plan") else opts["--plan"],
             "" if opts.get("--plan") else " at %s" % sha[:12], len(todo), len(todo_batches), k, market,
             ", ".join(regions)))
    print("submit rule: %s" % submit_state(stage, entries, len(rows), None, recs,
                                           R.load_instance_hours(INSTANCE_HOURS)))
    if not todo:
        if submitting:
            raise SystemExit("REFUSE: no run id of stage %s is left to launch: each of its %d has a launch record "
                             "(submit rule)" % (stage, len(rows)))
        print("NOTHING TO LAUNCH")
        return 0
    fail, note = guards(stage, commit, todo, recs, submitting, plan, stage_rids=stage_rids, entries=entries)
    if opts.get("--plan"):
        fail.append("--plan: a draft plan file is a dry run only")
    if market == "spot":
        fail.append(SPOT_REFUSAL)
    with tempfile.TemporaryDirectory(prefix="fr1_bake_") as td:
        baked = {}
        for row in todo:
            rid = rid_of(row)
            arm, task, seed, m, s, kk = row
            try:
                job, prov = J.bake(arm, task, seed, stage, sha, td, m, s, kk)
            except (ValueError, RuntimeError) as e:
                fail.append("bake %s: %s" % (rid, e))
                break
            js = hashlib.sha256(Path(job).read_bytes()).hexdigest()
            if prov.get("job_sha256", js) != js:
                fail.append("bake %s: its job_sha256 is not the SHA-256 of the job.py it wrote" % rid)
                break
            baked[rid] = (Path(job), dict(prov, job_sha256=js))
        print("\n%-5s %-46s %s" % ("batch", "run", "s3 prefix"))
        for b, batch in enumerate(todo_batches):
            for row in batch:
                print("%-5d %-46s %s" % (b, rid_of(row), prefix(stage, rid_of(row))))
        print("\nper instance: per-run timeout %d min, watchdog %d min without a status.json update, backstop "
              "shutdown at runs x %d + %d min, terminate on shutdown, %d GB gp3, %s only" % (
                  PER_RUN_MIN, STALL_MIN, PER_RUN_MIN, BACKSTOP_PAD_MIN, VOLUME_GB, TYPES[0][0]))
        n = sum(len(b) for b in todo_batches)
        worst = sum(backstop_min(len(b)) / 60.0 for b in todo_batches) * TYPES[0][1]
        print("estimate (planning, %.3f h per run): USD %.2f at %s; worst case (every instance to its backstop): "
              "USD %.2f" % (PLAN_H, n * PLAN_H * TYPES[0][1], TYPES[0][0], worst))
        print("caller profile: %s (checked with sts get-caller-identity before any AWS call; root is %s)"
              % (caller_profile(), "allowed (--allow-root, approvals.json caller_root)" if _CALLER.get("allow_root")
                 else "refused"))
        if _CALLER.get("root_refusal"):
            fail.append("--allow-root: " + _CALLER["root_refusal"])
        for x in note:
            print("  note: %s" % x)
        if "--show-userdata" in opts:
            print("----- user data, batch 0 -----\n%s-----" % render(stage, [rid_of(r) for r in todo_batches[0]]))
        if not submitting:
            for f in fail:
                print("  --submit would REFUSE: %s" % f)
            print("\nDRY RUN: nothing uploaded or launched, no AWS call, no launch record written.")
            return 0
        if fail:
            raise SystemExit("\n".join("REFUSE: %s" % f for f in fail))
        check_caller()
        fail = aws_guards(stage, todo, regions, market)
        try:            # a live instance of any FR-1b stage with no launch record: a --submit stopped mid-launch
            fail += unrecorded_problems(load_launches(), live_instances(STAGES))
        except (RuntimeError, KeyError, TypeError, AttributeError, ValueError) as e:
            fail.append("could not list the live instances of the FR-1b stages: %s" % str(e)[:300])
        hours = None
        ceiling = plan_ceiling(plan, stage)
        if not fail:
            srecs = [r for r in recs if r.get("instance_id") and r.get("stage") == stage]
            info = settle_info(srecs, instance_info(srecs)) if srecs else {}     # one fresh read, used twice
            hours = record_hours(srecs, info)
            measured = []
            fail = budget_guard(stage, todo, recs, measured, hours, ceiling)
            for x in measured:
                print("  measured before launch: %s" % x)
            fail += submit_problems(stage, load_submits(), load_launches(), hours, stage_rids)   # with fresh hours
            fail += fresh_state_problems(stage, srecs, info)     # EC2's state now, whatever the hours file says
        if fail:
            raise SystemExit("\n".join("REFUSE: %s" % f for f in fail))
        return submit(stage, todo_batches, baked, regions, market, hours, ceiling,
                      entry={"commit": sha, "stage_run_ids": stage_rids, "verdict_sha256": gate["verdict_sha256"],
                             "cells_yield_sha256": gate["cells_yield_sha256"],
                             "cells_supply_sha256": gate["cells_supply_sha256"]})


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

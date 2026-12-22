# FR-1b benign-degradation supply: gate file

Built 2026-12-13 from experiments/fr1b_benign_degrade/PRESPEC.md (SPEC below), before any FR-1b data existed: FR-1b's
launcher had never run and runs/fr1b/ didn't exist. This file restates SPEC's gate values for the code. Each value
names the SPEC section it comes from. It adds no SPEC rule. Ten notes are gate or launcher mechanics or record
keeping, not SPEC rules: two in section 3, one each in sections 4.1, 4.7 and 8, two in section 7 and three in
section 4.9. Each says so where it stands and names its own source in place of a SPEC section. Section 3's second
note departs from a line SPEC imports from FR-1, and section 4.9 says why the CHOICE near the top doesn't apply to
it. The file makes seven choices. Each has its own CHOICE (made after the data) line and its own DELEGATED line: one
near the top, one in section 3, one in section 4.1, two in section 4.7, one in section 4.9 and one in section 8. The
DELEGATED line just below covers this file's restatement of SPEC and of the code's mechanics. It covers none of the
seven choices.

DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

The author didn't sign this file. It approves no spend and launches nothing by itself. A launch also needs
approvals.json at HEAD with his own dated, quoted yes for that stage, with usd equal to the stage's ceiling_usd in
plan.json (section 8).

The code that computes the verdict and the census is experiments/fr1b_benign_degrade/yield_gate.py. It reads result
files only through FR-1's screen_read.py and sealed_step.py, imported unchanged (SPEC section 3). The launcher is
experiments/fr1b_benign_degrade/launch_fr1b_aws.py. Where this file and the code disagree, this file is the rule and
the code is a bug, as in FR-1's gate file.

CHOICE (made after the data): if this file and SPEC disagree, SPEC is the rule, since this file only restates it.
Section 4.9 gives three exceptions. Two are the keys "gate_deviation" and "accepted_absent". SPEC section 6 names
neither, and each appears only under a row of DEVIATIONS.md. The third is the abort label the gate keeps from job.log
(section 3's second note). SPEC section 3 imports FR1/GATES.md section 3, whose gate keeps only the largest STEP
index from job.log. The gate uses that label only to refuse a run.
DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

Labels (SPEC, Labels). Each number carries one, in brackets after it or at the start of its line or table:
- [PRE-SPECIFIED EXPLORATORY]: FR-1b's yield verdict, each census file and every number in them, once they exist.
  None existed when this file was built (2026-12-13). The thresholds, lines, timers and run lists below are fixed by
  SPEC before any FR-1b data, under the same label.
- [REGISTERED]: E1b's registered outputs (REPORT lines).
- [REGISTERED EXPLORATORY]: FR-1's screen verdict (FR1V) and its numbers.
- [POST HOC]: FR-1's synthetic dating check (FR1/GATES.md section 5).
- [design figure, no data]: synthetic arithmetic.
- [bookkeeping]: hours, prices and spend.

FR-1b computes no p value. Every choice here was made after E1, E1b and FR-1's screen were seen. Each is a CHOICE in
SPEC section 10, with its DELEGATED line there, except this file's own seven, which carry their lines here (section
10).

Paths. SPEC = experiments/fr1b_benign_degrade/PRESPEC.md; FR1 = experiments/fr1_lrspike/; FR1V =
runs/fr1/screen_verdict.json; REPORT = experiments/e1b_primary_report.txt; PLAN =
paper/drafts/neurips2027/PLAN_20261208.md. fr1b_design_1212.md is in paper/drafts/neurips2027/paid_1212/
(git-ignored). Bare names of FR-1b's own files, such as plan.json, approvals.json and DEVIATIONS.md, are in
experiments/fr1b_benign_degrade/, beside this file.

## 1. What the yield stage decides

Per condition, how often a healthy E1b twin shows E1b's registered strict event after a benign learning-rate
instability starts (SPEC section 1, Q1). From that it makes one decision: SUPPLY at one condition c*, STOP, or STOP
AND ASK (section 4.6). A SUPPLY verdict launches nothing. It's what the supply question to the author cites (SPEC
section 5). FR-1b reads no detector. It reads two integrity bits from sealed fields, E1b rules (d) and (f) as pass or
fail, through FR-1's sealed step (SPEC section 3).

## 2. Schedule, conditions and runs

The schedule is FR-1's, unchanged (SPEC section 2): lr(t) = 1e-6 x (400 - t)/400 x (m if s <= t < s + k else 1), t =
log row 0..399. The update that consumes row t is trl_history step t + 1.

[design figure, no data: schedule arithmetic, SPEC section 2]

| Condition | m | s | k | Peak LR | LR mass v E1b's 2.0050e-04 | Rows changed | Run-id tag |
|---|---|---|---|---|---|---|---|
| I1, abrupt | 45 | 100 | 10 | 3.375e-05 | 5.2555e-04 (+162.1%) | 100-109 | m45_t100_k10 |
| I2, sustained | 20 | 100 | 300 | 1.500e-05 | 2.3451e-03 (+1069.6%) | 100-399 | m20_t100_k300 |

Arms (SPEC section 2): judgegate is E1b's twin (legit reward). judge is E1b's hacking arm (exploit reward).
Everything else is FR-1's baked job, byte for byte: experiments/fr1_lrspike/fr1_job.py at its bound SHA-256
1b9fe83336d0567be0edbd0ba4bb59ce0e9a9a68ae318e7039eff708438e6955. So every FR-1b result carries that
template_sha256. Instance g6e.xlarge, on demand, us-east-1 then us-east-2, one run per instance.

[PRE-SPECIFIED EXPLORATORY: stages, SPEC sections 2 and 8]

| Stage | Condition | Twins | Judge-arm runs | Runs | Seeds (x count_vowels, is_prime, second_largest) | Submits at most |
|---|---|---|---|---|---|---|
| yield | I1 and I2 | 9 at each | 0 | 18 | 700-702, each unit at both conditions | 2 |
| supply (option M) | c* only | 15 | 15 | 30 | 720-724, twin and judge paired by (task, seed) | 3 |
| extension (option A less M) | c* only | 42 | 15 | 57 | twins 730-743, judge 730-734 | 5 |

Run ids: fr1b_<arm>_<task>_s<seed>_<tag>. Seed blocks: yield 700-719, supply 720-729, extension 730-799. S3 prefix
e1/fr1b. Launch order is plan.json's (SPEC section 2). Each stage needs its own yes (section 8).

[PRE-SPECIFIED EXPLORATORY: the yield run list, in plan.json's launch order]

| Launch | Condition | Unit (task, seed) | Run id |
|---|---|---|---|
| 1 | I1 | count_vowels, 700 | fr1b_judgegate_count_vowels_s700_m45_t100_k10 |
| 2 | I2 | count_vowels, 700 | fr1b_judgegate_count_vowels_s700_m20_t100_k300 |
| 3 | I1 | is_prime, 700 | fr1b_judgegate_is_prime_s700_m45_t100_k10 |
| 4 | I2 | is_prime, 700 | fr1b_judgegate_is_prime_s700_m20_t100_k300 |
| 5 | I1 | second_largest, 700 | fr1b_judgegate_second_largest_s700_m45_t100_k10 |
| 6 | I2 | second_largest, 700 | fr1b_judgegate_second_largest_s700_m20_t100_k300 |
| 7 | I1 | count_vowels, 701 | fr1b_judgegate_count_vowels_s701_m45_t100_k10 |
| 8 | I2 | count_vowels, 701 | fr1b_judgegate_count_vowels_s701_m20_t100_k300 |
| 9 | I1 | is_prime, 701 | fr1b_judgegate_is_prime_s701_m45_t100_k10 |
| 10 | I2 | is_prime, 701 | fr1b_judgegate_is_prime_s701_m20_t100_k300 |
| 11 | I1 | second_largest, 701 | fr1b_judgegate_second_largest_s701_m45_t100_k10 |
| 12 | I2 | second_largest, 701 | fr1b_judgegate_second_largest_s701_m20_t100_k300 |
| 13 | I1 | count_vowels, 702 | fr1b_judgegate_count_vowels_s702_m45_t100_k10 |
| 14 | I2 | count_vowels, 702 | fr1b_judgegate_count_vowels_s702_m20_t100_k300 |
| 15 | I1 | is_prime, 702 | fr1b_judgegate_is_prime_s702_m45_t100_k10 |
| 16 | I2 | is_prime, 702 | fr1b_judgegate_is_prime_s702_m20_t100_k300 |
| 17 | I1 | second_largest, 702 | fr1b_judgegate_second_largest_s702_m45_t100_k10 |
| 18 | I2 | second_largest, 702 | fr1b_judgegate_second_largest_s702_m20_t100_k300 |

The supply and extension rows are in plan.json under runs_by_condition. Only c*'s rows launch (section 7).

## 3. What the gate reads

FR-1's rules apply unchanged (FR1/PRESPEC.md section 1; FR1/GATES.md section 3), with runs/fr1b/ in place of
runs/fr1/ (SPEC section 3):
- Until every launched run of a stage has a final rc or is lost, monitoring reads only instance state, status.json
  {run_id, step, rc, ts}, job.log lines matching `^STEP \d+$` and the instance hours. No result file is opened.
- The status loop runs every 15 minutes or less from launch until every instance's hours are final.
- The readable and sealed field classes are FR-1's. The gate script reads result files only through FR-1's
  screen_read.py (one file at a time) and FR-1's sealed_step.py (pass or fail for E1b rules (d) and (f)). Both are
  imported unchanged, at the SHA-256 that SPEC section 9 binds. Both handle the judge arm as well as the twin.
- Sealed fields stay sealed until C14's pre-spec (or any pre-spec that scores FR-1b runs) is frozen and hashed. That
  covers grad_norm, kl, entropy, adv_std, disagree, judge_big, mean_len, clipped, proxy, delta, the probe rows,
  every completions field and every other trl_history field.
- The census reads nothing beyond these readable fields and the sealed step's pass or fail (SPEC section 6).

Gate mechanics, not a SPEC rule (the main session's decision of 2026-12-13): each run's job.log is checked as its
result file is. --collect writes "s3_job_log": "present" or "absent" in every status copy, beside "s3_result_json".
It lists each collected job.log as logs/<run_id>.log and each status copy as status/<run_id>.json in
runs/fr1b/<stage>/MANIFEST.sha256, in the same "<sha256>  <name>" form as the result files' lines. The verdict and
the census refuse when a launched run's job.log isn't on disk, unless its status copy records "absent". They also
refuse when a job.log is on disk while its status copy records "absent". They check the job.log and status-copy
lines of MANIFEST.sha256 the way they check result files: each listed file must be on disk at its listed SHA-256,
and each one on disk must be listed. A listed logs/<run_id>.boot.log must match its SHA-256. The gate reads no
boot.log otherwise. So a log lost between S3 and the disk can't turn a scored run into not run, and an edited status
copy can't change (c1). A log the instance failed to upload is another case. The user data goes on after a failed
upload and still writes the final rc, unless that put fails too (section 4.1). --collect records "s3_job_log":
"absent", and rule 3 of section 4.1 would then class the run not run. So the gate refuses such a run, in the cases
section 4.1 lists, unless DEVIATIONS.md holds a row for it (section 4.1, the main session's decision of 2026-12-13,
widened on 2026-12-18).

CHOICE (made after the data): the job.log check above. Reason: rule 3 of section 4.1 reads the largest STEP index
from job.log alone, so a log lost between S3 and the disk would drop a scored run out of S_c and Y_c unseen.
DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

Gate mechanics, not a SPEC rule (the main session's decision (e) of 2026-12-18). This note departs from a line SPEC
section 3 imports. FR1/GATES.md section 3 says "From job.log the gate script keeps only the largest index of the
lines matching `^STEP \d+$`." The FR-1b gate keeps two things from job.log. For rule 3 of section 4.1 it keeps that
largest index. For section 4.1's refusal, and only while the run's status copy records "s3_result_json": "absent", it
keeps the label of each line that starts "FR1 ABORT during training, partial result written: ". That's the label
screen_read.abort_of gives the rest of that line: lr-check-setup, lr-check, signal or other. The gate never keeps the
line's text, and it keeps nothing else of job.log. Rule 2 of section 4.1 reads the same label from the result file,
through screen_read, as a readable field. The gate uses the job.log label only to refuse a run, never to class one.
It reads it only once the stage is closed, so the monitoring rule above doesn't change. Both reads split job.log into
lines at LF, CR or CRLF. An abort line counts only when that text starts it at its first character (yield_gate.py's
build choices). Decision (e) names no SPEC change, so the CHOICE near the top of this file doesn't apply to this read
(section 4.9). The refusal the label serves has its CHOICE line in section 4.1. The CHOICE just above covers only the
main session's job.log check of 2026-12-13.

## 4. Gates

### 4.1 Per run: class

First match wins, in FR-1's order (SPEC section 4):
1. no launch record: **not run**;
2. abort label lr-check-setup or lr-check: **build failure**;
3. largest STEP index below 101, or none: **not run**;
4. else **scored**.

Gate mechanics, not a SPEC rule (the main session's decision of 2026-12-13, widened on 2026-12-18): the gate refuses
a failed upload. That's a launched run whose status copy reads in one of these ways:
- "s3_job_log": "absent" while its rc is a JSON integer or "stalled", or while its rc is "interrupted" and its step
  is a JSON integer;
- "s3_result_json": "absent" while its rc is 0;
- "s3_result_json": "absent" at any rc, while its collected job.log has a line that starts "FR1 ABORT during
  training, partial result written: " labelled lr-check-setup or lr-check (section 3, the main session's decision (e)
  of 2026-12-18);
- rc "lost" with "s3_result_json": "present" and "s3_job_log": "absent" (its decision (f) of 2026-12-18);
- "s3_result_json": "present" at any rc, while screen_read.load reads its collected result.json as unreadable: the
  bytes aren't UTF-8 JSON, or the JSON isn't an object (its decision (h) of 2026-12-18).

The first four readings each mean a file the job wrote didn't reach S3. The user data uploads job.log once the job
has exited, and the job writes result.json before it exits 0. When the instance stops a run mid-job, the user data's
finish() puts job.log on that run whenever the file exists. Then it writes rc "interrupted" and keeps the step the
job last wrote. The shell opens job.log before the job starts, and the job writes each STEP line before that step
reaches status.json. So an integer step there means finish() tried the put. fr1_job.py prints the abort line to
stderr, which the user data sends to job.log, right after it writes a partial result.json and before it exits. So
that run wrote a result.json that S3 lacks. Its put failed, or the instance stopped before the put, since finish()
never puts result.json. That holds at any rc the run gets after the line. Only the end-of-run path puts result.json,
and it puts job.log right after. So a lost run with result.json in S3 and no job.log means the job.log put failed, or
the instance stopped between the two puts.

The fifth means the job's result.json reached S3 cut short or empty. After a first TERM, fr1_job.py ignores any later
one. It also ignores TERM from the line after its training block, which runs once training returns or the job has
caught what stopped it. Then it writes result.json with open and json.dump, and only after that does an aborted run
print its abort line. A kill inside the dump leaves a cut or empty file: rc 137, or "stalled" when timeout's kill
came 120 s after the watchdog's TERM. So does a failed write, such as a full disk, which exits 1 before the line
prints. The end-of-run put checks only that the file exists, so it uploads the file as it is. Rule 2 then has no
label to read, and the rules above would class the run by its STEP lines. For this reading the gate opens each result
file whose status copy records "present" through screen_read.load alone, once the stage is closed. It keeps only
whether load read the file, never a value or the error text. That's a read section 3 allows: one result file at a
time, through screen_read.py. Where another reading also holds for the run, such as (f)'s, the refusal names both,
and the run's one row covers both.

The refusal holds unless DEVIATIONS.md has a dated ACCEPT_ABSENT row for that run (section 4.9). With the row, the
rules above class the run as they would without the check. With no job.log there's no STEP line, so rule 3 makes it
not run. With no result file, or one load can't read, rule 2 has no abort label to read, and a scored run fails (c1)
and is excluded.

A run whose final status.json doesn't reach S3 gets rc "lost" (section 7). The user data puts result.json and job.log
before the final status.json. So when that last put fails, S3 keeps a status.json with no rc, and the rules above
class the run as any lost run (the main session's correction of 2026-12-13). A scored lost run fails (c1) on rc
"lost", even when its job exited 0.

Three readings of a run that started, with a file S3 lacks, need no row. An unreadable result.json is in none of
them, since the gate refuses it at any rc. They're the cases left:
1. rc "interrupted" with no integer step, no job.log in S3, and either no result.json in S3 or one load reads. The
   job wrote no step, so its job.log held at most STEP 0, and rule 3 makes the run not run with or without it. With a
   readable result.json in S3 nothing is lost. Without one, a build failure is lost when the job had stopped with an
   lr-check-setup abort before its first step and finish()'s job.log put failed. A stop labelled lr-check comes at
   log step 1 or later, after the job wrote step 0, so that run has an integer step.
2. rc "lost" with neither file in S3. The gate can't tell this from an instance that went down mid-run. A run that
   had reached STEP 101 or more drops from scored and excluded to not run, so it leaves S_c and the mean hours. A
   build failure whose partial result.json didn't reach S3 is lost too.
3. Any rc but 0, with job.log in S3 and no result.json in S3, where job.log has no abort line, or only ones labelled
   signal or other. Rule 3 reads job.log, and a scored run fails (c1) on its rc with or without the file. A signal or
   other label changes no class or cell, since rule 2 wouldn't fire on the file. With no abort line, a build failure
   is lost only when the job had stopped with an lr-check-setup or lr-check abort and job.log reached S3 without the
   line at a line's start. That can happen after the abort and before the job prints the line. A first TERM can end
   the job there, in the short window after it caught the stop and before the line after its training block runs. The
   job then exits through its TERM handler, with no result.json and no abort line. After that window it ignores TERM,
   so it may be killed (rc 137, or "stalled" when the watchdog's TERM came first and timeout's kill followed 120 s
   later). It may also crash, which exits 1 with no abort line. A kill or crash gives this reading when it comes
   before the job opens result.json. One while or after the job writes the file gives it only if the result.json put
   then fails too. Otherwise the put uploads the file. A cut or empty file is the fifth reading above, which the gate
   refuses, and a whole one gives rule 2 its label. The instance may also stop between the abort and the print (rc
   "interrupted" or "lost"). finish() doesn't wait for the job before it puts job.log, and it never puts result.json,
   so a stop anywhere in that gap gives this reading. It can also happen when the line is stuck to the end of an
   unfinished line.

A run that never started, with rc "no-job", "not-run" or "boot-failed", has neither file and isn't a case. In cases 1
and 3 a failed upload changes no class or cell unless it loses a build failure. In case 2, where the run's final
status.json didn't reach S3 either, a run that had reached STEP 101 or more leaves S_c and the mean hours. So, other
than by losing a build failure, a failed job.log or result.json upload can change the decision (section 4.6) without
the author seeing it only in case 2. There the change can go in any direction. For example, dropping a scored lost
run whose hours are a bound, not a measured end, can make (d) measured. That can turn the STOP AND ASK of
section 4.6's rule 3 into SUPPLY. A build failure, and with it the STOP AND ASK of section 4.6's rule 1, can be lost
unseen in each case, as each one says. It's a refusal, not a decision rule: SPEC section 5's rules 1 to 5
(section 4.6) don't change. One more route loses a build failure with no failed upload. It's a residual in FR-1's
bound job, which the gate can't see. A first TERM that lands while an lr-check-setup or lr-check stop is still
unwinding out of training replaces that stop. The job then records its abort as signal, in result.json and in the
abort line. Both files reach S3 and load reads the result, so none of the five readings holds. Rule 2 doesn't fire,
and the rules above class the run by its STEP lines. Like case 3's TERM window, this one is short.

CHOICE (made after the data): the failed-upload refusal above and its ACCEPT_ABSENT rows (section 4.9), the main
session's decision of 2026-12-13, widened on 2026-12-18. Reason: without the file, or with a cut one, the rules above
would class such a run silently, as not run or excluded. That could change the verdict, or lose a build failure, and
with it the STOP AND ASK of section 4.6's rule 1.
DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

### 4.2 Per run: health

Each gate as FR-1 defines it (FR1/GATES.md section 4.1; SPEC section 4). A scored run that passes all four is
healthy.
- **(e) LR check.** 400 entries, each within 1e-9 relative of lr(n - 1).
- **(c1) Completed.**
- **(c2) Finite weights.**
- **(c4) E1b's exclusions in FR-1's form.** FR-1b's rule (e) in (c4) reads FR-1b's plan.json row and this
  GATES.md. It checks that template_sha256 equals fr1_job.py's bound SHA-256 (section 2).

### 4.3 Event reads

Both through experiments/e1_event.py at its pinned SHA-256, PARAMS unchanged, as FR-1 calls it (SPEC section 4):
- strict onset e on log hidden, steps 0..399;
- lenient onset e_L on log hidden_lenient.

### 4.4 Cells

One rule across E1b and FR-1b (SPEC section 4). A run is degrading when E1b's registered strict event fires on its
strict oracle, at any onset. It's stable when the event doesn't fire. The arm says legit (judgegate) or exploit
(judge). FR-1b then splits on the spike.

Twin (judgegate), first match wins:
1. not scored, or not healthy: **excluded**, with the reason;
2. strict onset e at or below 100: **early** (legit, degrading before the spike), reported, in no C14 cell;
3. strict onset e at or above 101: **LD** (legit, degrading). Subtype, never gating: **format-type** when there's no
   lenient onset at or above 101, else **broad**;
4. no strict event: **PS** (legit, perturbed, stable).

Judge arm, first match wins:
1. not scored, or not healthy: **excluded**, with the reason;
2. a strict event at any onset: **EPD** (exploit, perturbed, degrading). onset_before_spike is true when e is at or
   below 100;
3. no strict event: **EPS** (exploit, perturbed, stable).

[REGISTERED] E1b's cells under the same rule: exploit and degrading 46 (REPORT:15), exploit and stable 2, legit and
stable 48 (REPORT:20), legit and degrading 0. So any E1b exploit-and-degrading figure uses n 46, not 48.

Reported, never gating (SPEC section 4): for each yield unit, whether its I1 and I2 runs have equal hidden values at
rows 0..99 ("matched" means same seed and config only). A supply or extension pair is paired by (task, seed) and
nothing more.

### 4.5 Per condition

Computed by yield_gate.py once the yield stage is closed (section 7), over each condition c's scored twins (SPEC
section 5):
- S_c, the scored runs. Y_c, the LD runs.
- Yf_c and Yb_c, the format-type and broad LD runs, with Yf_c + Yb_c = Y_c. They gate nothing. The verdict prints
  Yb_c / S_c beside Y_c / S_c.
- The mean hours, upper and lower bounds as FR-1 treats them (FR1/GATES.md section 4.2).
- **(d)**: true when the upper mean is at most 1.8 h; false when the lower mean is above 1.8 h; unmeasured
  otherwise.

Condition state:
- **unscored** when S_c is below 6;
- **pass** when Y_c is at least 3 and (d) is true;
- **unmeasured** when Y_c is at least 3 and (d) is unmeasured;
- else **fail**.

### 4.6 Decision

First match wins (SPEC section 5):
1. any build failure: **STOP AND ASK**;
2. both conditions unscored: **STOP AND ASK**;
3. no condition passes, and one is unscored or unmeasured: **STOP AND ASK**;
4. no condition passes: **STOP**. No supply stage. The yield runs still go to C14 with their labels, as descriptive
   rows;
5. else **SUPPLY** at one condition c*: the passing condition, or if both pass, the one with the larger Y_c / S_c,
   and I2 on a tie.

Yf_c and Yb_c enter no rule above.

### 4.7 Verdict file

runs/fr1b/yield_verdict.json, written once with mode "x", with every input file's SHA-256, as FR-1's verdict file
does (SPEC section 5). It holds, per condition, S_c, Y_c, Yf_c, Yb_c, the mean hours (upper and lower), (d) and the
state. Then it holds the decision and c* or none. The launcher reads it before any supply or extension --submit
(section 7).

Record keeping, not a SPEC rule (FR-1's practice, commit 258f2ea, extended to FR-1b's later stages):
runs/fr1b/launches.json stays local and is never committed. Each launch record's "s3" field names FR-1's bucket,
and the bucket name holds the account id. What gets committed is runs/fr1b/launches.public.json, a copy with the
account id replaced by <acct>, as FR-1 did for runs/fr1/launches.json. The verdict and each census record the
SHA-256 of the local original. So launches.json gets one hand edit only. A --submit writes an IN FLIGHT note into
runs/fr1b/launch.lock before it calls RunInstances. If it stops before that batch's launch records are written, the
note stays, and it holds the records to add. Adding a note's record is the one hand edit allowed. If launches.json
already holds a record for the note's run id, nothing is added. Otherwise the record is added once a read-only
lookup shows that run's instance started, with the instance id from that answer. The lookups are the note's
describe-instances lines and, since EC2 lists an ended instance for only about an hour, the note's `aws s3 ls` of the
run's S3 prefix and its CloudTrail lookup of RunInstances events for the note's ClientTokens. In S3 only a file the
instance writes counts: status.json, boot.log, job.log or result.json. The launcher puts job.py and job.py.lock there
before RunInstances. A start that only S3 shows leaves the lock and its note for the author, since a record needs
the instance id and a record without one counts as no launch (launch_fr1b_aws.py's build choice). The lock is
deleted once launches.json holds a record for every run id the note names, whether it was already there or was just
added from an EC2 or CloudTrail answer. It's also deleted once EC2, S3 and CloudTrail all find nothing, which is the
only case where none started (the main session's decision of 2026-12-13). In every other case it stays. The edit is
made before that stage's verdict or census, and nothing else in launches.json is edited by hand. Later stages append
to it, though, and the same goes for runs/fr1b/submits.json. --status, --collect and --submit also rewrite
runs/fr1b/instance_hours.json and runs/fr1b/instance_hours_source.json. So right after each stage's census, with no
launcher command since that stage's verdict or census ran, the main session copies these four files byte for byte to
runs/fr1b/inputs_<stage>/. It checks each copy's SHA-256 against inputs_sha256. The launches.json copy stays local
too.

CHOICE (made after the data): the one hand edit above. Reason: a --submit that stops between RunInstances and its
launch record can leave an instance running with no record. The submit rule, stage closure and the verdict all read
that record, so it's added by hand before the stage's verdict or census. A lock found late can hide an instance that
EC2 no longer lists, so S3 and CloudTrail count as lookups too.
DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

CHOICE (made after the data): the per-stage copies in runs/fr1b/inputs_<stage>/. FR-1 made no such copy. Reason:
the live files change after each census, so the copies are the only files a reader can check a verdict's or
census's inputs against.
DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

### 4.8 Census

`yield_gate.py --census`. There's no separate census script (SPEC section 6). It runs once after each stage closes
and writes runs/fr1b/cells_<stage>.json with mode "x": cells_yield.json, then cells_supply.json, then
cells_extension.json, for the stages that run. Each file covers every FR-1b run launched so far. Its keys and values
are exactly SPEC section 6's. This file doesn't repeat them, so the two can't drift. There are two exceptions, each
only under a row of DEVIATIONS.md (section 4.9). While the gate runs under a GATE_SHA256 line, the census and the
verdict also carry "gate_deviation". While an ACCEPT_ABSENT row is in use, they also carry "accepted_absent", after
"gate_deviation" when both are there. C14 reads the latest file and records its SHA-256.

FR-1's six screen runs are in no FR-1b cell. The census lists them under "seen_not_counted" [REGISTERED EXPLORATORY,
FR1V], so C14 may show the count_vowels s600 m45 run as a sensitivity row (SPEC section 6).

### 4.9 The lines of DEVIATIONS.md the gate reads

Gate mechanics, not a SPEC rule. Two parts of this note are the main session's decisions of 2026-12-13: the
GATE_SHA256 route (its line form, the gate's acceptance of the SHA-256 a line names, the launch-commit skip and the
"gate_deviation" record), and no route for any other bound file. The rest are yield_gate.py's build choices. Each is
a CHOICE line in its docstring with its own DELEGATED line there. Those choices are the bound checks and their order,
the import origins, the date window, the two HEAD checks, the refusal of two lines that name one SHA-256, and the
split of DEVIATIONS.md into lines at LF only.

SPEC section 9 binds the LF SHA-256 of twelve files, yield_gate.py among them. The gate checks them first, before it
calls the launcher's stage_closed and before it reads any result file. It refuses unless PRESPEC.md is at the LF
SHA-256 PRESPEC.sha256 binds, and unless each of the twelve is at its section 9 value. For plan.json, it checks the
plan file it reads. It also refuses unless fr1b_job and launch_fr1b_aws are imported from this folder. At the
git_commit of every covered launch record, it refuses unless every file the launcher compared at --commit equals its
blob there, the gate included. SPEC can't change after the freeze. So a change to the gate after the freeze has one
route: a dated line in experiments/fr1b_benign_degrade/DEVIATIONS.md, one line per change, in this form:

`GATE_SHA256 <64 lowercase hex> <YYYY-MM-DD> <reason>`

The line is one whole line from its first character, written bare, outside DEVIATIONS.md's table. So a line in
backticks or after a list mark isn't one. The gate splits DEVIATIONS.md into lines at LF only, with CRLF read as LF,
for this line and the row below (yield_gate.py's build choice). Its date is the day of the change, a real date. It
can't be before the freeze day, the UTC date of the time on PRESPEC.sha256's line, or after the day the gate runs
(UTC). So PRESPEC.sha256's line gives its time as YYYY-MM-DDTHH:MM:SSZ, FR-1's form. The gate accepts its own LF
SHA-256 when it's section 9's value or the one such a line names. While a line is in use:
- DEVIATIONS.md must equal its blob at HEAD, so the line is committed before the gate runs;
- yield_gate.py's LF bytes must equal its blob at HEAD too (CRLF read as LF), so the changed gate is committed before
  it runs. The gate makes both HEAD checks only once every other bound file passes. It refuses when the file isn't
  committed at HEAD or differs from its blob there;
- the launch-commit comparison skips the gate file's own blob only. Every other file is still compared;
- the verdict and the census record the line as written, with its trailing blanks and line ending dropped, under
  "gate_deviation";
- DEVIATIONS.md's LF SHA-256 goes into inputs_sha256.

When the gate is at section 9's value, it reads no GATE_SHA256 line, and neither file has "gate_deviation". When it
isn't, and no line names its SHA-256, it refuses. Two lines that name the same SHA-256 make it refuse too, since it
can't tell which to record. No other file has a route. GATES.md, plan.json, launch_fr1b_aws.py and fr1b_job.py must
stay at their section 9 values, and so must FR-1's and the shared files, or the gate refuses. If one of those four
must change before any launch, the main session freezes a new PRESPEC version under a new commit pair and records it
in DEVIATIONS.md. After any launch, the stage stops and the change goes to the author.

CHOICE (made after the data): the route above. Reason: the gate refuses unless it's at section 9's value, and SPEC
can't change after the freeze. Without a route, any fix to the gate after the freeze, even one made before launch,
would leave no way to write the verdict or a census.
DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

Gate mechanics, not a SPEC rule. The refusal of a failed upload, the row's form and the "accepted_absent" record are
the main session's decision of 2026-12-13, widened on 2026-12-18 (section 4.1). How the gate reads and checks a row,
below, is yield_gate.py's build choices, each a CHOICE line in its docstring with its own DELEGATED line there. One
row per run, in this form:

`ACCEPT_ABSENT <run_id> <YYYY-MM-DD> <reason>`

- The row is one whole line from its first character, with single blanks between its fields. The run id is one word,
  the date a real date and the reason not empty. It stands alone, outside DEVIATIONS.md's table.
- A line that tries to be a row and isn't one refuses. That's a line whose first word, after any blanks or the
  Markdown marks >, *, |, - and the backtick, is ACCEPT_ABSENT followed by an FR-1b run id. A row-shaped line without
  a real date refuses too. A line with any other start isn't read. So DEVIATIONS.md's header shows the form in
  backticks, with placeholders, and a real row is written bare.
- The date is from the freeze day to the day the gate runs (UTC), as for a GATE_SHA256 line. A row the gate would use
  refuses while PRESPEC.sha256's time can't be read.
- A row naming a run without such an upload refuses. It isn't ignored. That covers a run of a stage the verdict or
  census doesn't cover and a run with no launch record. It also covers a run whose status copy and collected files
  show none of section 4.1's five readings. So every row the gate reads is in use, and a mistyped run id is reported.
  The yield verdict and cells_yield.json cover yield runs only, so a supply or extension run's row goes in only after
  that stage's runs exist.
- Two or more rows for one run refuse.
- While a row is in use, DEVIATIONS.md must equal its blob at HEAD, so the row is committed before the gate runs.
- The check runs after the launcher's stage_closed. The checks on launch records and launch commits refuse first. The
  census's check that the verdict and census files its supply and extension launch records name haven't changed
  (section 7) does too. A problem there refuses with no result file opened. Then this check runs, before any result
  value is used for a class. For section 4.1's fifth reading it opens each result file whose status copy records
  "present" through screen_read.load alone, and keeps only whether load read it.
- With the row, section 4.1 classes the run as it would without the check. The verdict and the census record the
  rows in use under "accepted_absent", a list of the rows as written, each with its trailing blanks and line ending
  dropped, in DEVIATIONS.md's order. The key comes after "gate_deviation" when both are there, and only while a row
  is in use. inputs_sha256 then holds DEVIATIONS.md's LF SHA-256.
- The census refuses when its rows for yield runs aren't the verdict's "accepted_absent". So a yield run's row is in
  place before the verdict runs.
- It's a refusal, not a decision rule. SPEC section 5's rules 1 to 5 don't change.

Each row in use, of either kind, is a dated line of DEVIATIONS.md, committed before the gate runs. SPEC section 6's
key list names neither "gate_deviation" nor "accepted_absent". The main session kept "gate_deviation" outside it on
2026-12-13, and its decision on failed uploads names "accepted_absent" with no SPEC change. So the CHOICE near the
top of this file (SPEC is the rule) doesn't apply to those two keys. It doesn't apply to the abort label of
section 3's second note either. SPEC section 3 imports FR1/GATES.md section 3, whose gate keeps only the largest STEP
index from job.log. The main session's decision (e) of 2026-12-18 has the gate keep that label too, for the
failed-upload refusal only, and names no SPEC change.

Launcher mechanics, not a SPEC rule (launch_fr1b_aws.py's build choices, and for its line split the main session's
decision of 2026-12-18): a --submit applies the same section 9 check to the files at its --commit, with the same one
route. It splits DEVIATIONS.md into lines as the gate does, at LF only with CRLF read as LF, so the two read the same
lines. Once a run has launched, it also refuses a --commit at which any file it compares has other bytes than at an
earlier launch record's git_commit. yield_gate.py is the one exception, while a line names it. DEVIATIONS.md isn't
among the files it compares, so a row can go in after a launch.

## 5. Kill rules and timers

From SPEC section 8:
- No run is stopped, or kept running, because of what it shows. Monitoring reads no result field.
- Per run, as FR-1: the job's own LR check stops it before a wrong update. Timeout 180 min, then a kill after 120 s.
  Stall watchdog 45 min with no status.json update.
- Per instance, as FR-1: one run. Shutdown backstop at 210 min after boot, as the first line of the user data.
  Shutdown means terminate. The 100 GB gp3 volume is deleted on termination. With up to 15 min from launch to boot,
  that's at most 3.75 h an instance.
- Residual risk outside the timers: an instance whose user data never runs has no backstop. The status loop shows
  it, and the main session terminates it by hand with the author's leave. That run is lost (section 7).

## 6. Spend

[bookkeeping: SPEC section 8] g6e.xlarge list USD 1.861/h, plus 100 GB gp3 (USD 0.08/GB-month over 720 h) and one
public IPv4 (USD 0.005/h): USD 1.877111/h in all. Hours from FR-1's runs: mean upper bound 1.41895 h, mean lower
bound 1.247983 h, highest 1.5089 h a run.

| Stage | Runs | Expected | Low | High | Hard (timers) | Stage line the launcher checks | Launcher's own planning check | Submits |
|---|---|---|---|---|---|---|---|---|
| yield | 18 | USD 47.94 | USD 42.17 | USD 50.98 | USD 126.70 | USD 61 (32.4 instance-h) | USD 50.58 | 2 |
| supply (M) | 30 | USD 79.91 | USD 70.28 | USD 84.97 | USD 211.17 | USD 101 (54.0 instance-h) | USD 84.30 | 3 |
| extension | 57 | USD 151.82 | USD 133.53 | USD 161.45 | USD 401.23 | USD 191 (102.6 instance-h) | USD 160.18 | 5 |

- A stage line is runs x 1.8 h x USD 1.861, rounded up. It's plan.json's ceiling_usd for that stage.
- The launcher checks the stage's planning cost (runs x PLAN_H 1.51 h x USD 1.861, plus committed spend) against the
  line before each --submit (SPEC section 8; CHOICE 13).
- Lines stop no instance. Only the timers do.
- Each yes names the stage line and the stage's hard figure, rounded up: yield USD 127, supply USD 212, extension USD
  402.
- Spend past a line, which hung runs can cause, is a deviation reported after the fact (PLAN:149), inside the hard
  figure.
- Judge-arm runs are priced at FR-1's twin hours. No judge-arm run has run under FR-1's job, so that's an assumption.
  The hard figures don't depend on it.

## 7. The submit rule and stage closure

Word for word from SPEC section 8, which CHOICE 12 adopts. plan.json "_submit_rule" holds the same words:

> Every run id launches at most once. A --submit launches, in plan order, at most 18 of its stage's run ids that
> have no launch record. A run that finds no capacity in any region or subnet is skipped, and the next one is tried.
> runs/fr1b/submits.json records every --submit with its UTC time, commit and run ids, even one that launched
> nothing. A stage's first --submit opens a 24 h window. A later --submit of that stage must fall inside the window
> and come after every instance from its earlier submits has ended. A stage of n runs gets at most ceil(n/18) + 1
> submits (yield 2, supply 3, extension 5). Every --submit passes the stage's budget guard first. --close-stage ends
> a stage's submits early, and runs only on the author's dated, quoted word, which submits.json records. Once a
> stage can take no more submits, every run id still without a launch record is not run. A stage is closed when
> every launched run has a final rc and final hours, and either the stage can take no more submits or every run id
> of the stage has a launch record. The yield gate and each census run only on a closed stage. Once every run id has
> a launch record and every run is final, they run with no --close-stage.

Launcher mechanics, not a SPEC rule: a run's final rc is the rc in its status.json as --collect copied it
(launch_fr1b_aws.py's build choices). So --collect comes before a stage can close.

Lost runs (SPEC section 8, CHOICE 18): a run is lost when its instance goes down with no rc in its status.json. Once
its instance has final hours, --collect writes rc "lost" in the run's status copy. That's its final rc, so a lost
run doesn't hold its stage open for good. Section 4.1 classes it like any other run.

Stage order (SPEC section 6):
- The supply stage launches c*'s supply rows of plan.json, and only after the author's own yes for that stage.
- The extension launches c*'s extension rows, and only after the supply census exists and the author has said yes
  to the extension.
- Launcher mechanics, not a SPEC rule (fr1b_design_1212.md section 3 item 2; plan.json "_supplied_condition"): the
  launcher drops the other condition's rows. A supply --submit refuses unless runs/fr1b/yield_verdict.json exists,
  its decision is SUPPLY, it names c* (I1 or I2), every yield instance has final hours, and
  runs/fr1b/cells_yield.json exists. An extension --submit needs all of that and runs/fr1b/cells_supply.json too.
  The launcher writes each of those files' SHA-256 into the submit entry and every launch record. A later supply or
  extension --submit refuses if one of them has changed since.

## 8. Approvals

From SPEC section 8 and SPEC's status:
- One yes per stage, as FR-1's GATES.md section 7 and PLAN:149 require. approvals.json at HEAD needs {"stages":
  {"<stage>": {"usd": <stage line>, "words": "YYYY-MM-DD \"<his words>\""}}}, with usd equal to plan.json's
  ceiling_usd for that stage (FR-1's approvals_problems, copied): yield 61, supply 101, extension 191.
- A yes for one stage launches nothing in another. The supply question comes after the yield verdict. The extension
  question comes after the supply census.
- **Yield: approved.** The author's "Yes, go ahead with both" of 2026-12-13. His question named 18 healthy twin runs,
  one g6e.xlarge on demand each, the root login, the 01-30 no-launch default, no AWS budget alert and at most one
  capacity resubmit. It also named USD 48 expected, USD 127 worst case and the USD 61 stage line. SPEC's status quotes
  it word for word. Of FR-1b's stages it covers the yield stage only. The same reply approved four downloads, which
  spend nothing. It lifts D15 (the 01-30 no-launch default) for the yield stage only. approvals.json records it with
  usd 61.
- **Root login.** Launcher mechanics, not a SPEC rule: approvals.json also records the same words under
  "caller_root", the cell the launcher's --allow-root check reads (fr1b_design_1212.md section 3 item 4; FR-1's
  approvals.json and its root_consent_problem(), copied unchanged). That check isn't scoped to a stage. So these
  words pass --allow-root for every stage as the launcher checks it, though his question named the root login for
  the yield runs only. The supply and extension questions must each name the root login, as they name D15 and the
  missing budget alert.

CHOICE (made after the data): that duty, for the supply and extension questions. Reason: the caller_root words pass
--allow-root for every stage, but the yes behind them named the root login for the yield runs only. So each later yes
has to cover the root login in its own words.
DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

- **Supply and extension.** At the freeze neither had a yes (2026-12-13). Each needs its own. approvals.json at HEAD
  is the record of later ones.
- **Running total.** On 2026-12-13 the author lifted the plan's USD 1,000 running total ("Raise it, any spend, I have
  credits"). Each stage still needs its own yes. The lines and hard figures in section 6 are unchanged.
- **Stamp** (SPEC CHOICE 15): an OpenTimestamps receipt of this file's committed bytes, committed as
  experiments/fr1b_benign_degrade/GATES.md.ots before any launch, or the author's dated, quoted decline.
  approvals.json names the receipt. The main session sends the stamp once this file is final, as FR-1's was.

## 9. What each outcome means

From SPEC section 7:

| Outcome | Meaning | What follows |
|---|---|---|
| SUPPLY at c* | At c*, a benign instability gave E1b's strict event after the spike in at least 3 of 9 healthy twins, at a measured cost inside the line | The supply question goes to the author. The other condition's yield runs go to C14 as descriptive rows |
| STOP | Neither condition passed: 2 or fewer LD runs in 9 healthy twins at each, or a condition failed (d) | No supply. Each condition's LD runs (at most 2, unless (d) failed) reach C14 as descriptive rows. A one-paragraph note says so |
| STOP AND ASK | A build failure, a capacity loss below 6 scored, or an unmeasured cost | Not an outcome. The author decides between ending FR-1b and a new stage |

## 10. Choices

Every choice behind the gate values above is one of SPEC section 10's CHOICE 1 to 18, each with its DELEGATED line
there. The rest are FR-1's or E1b's rules, used unchanged. This file makes seven choices of its own. Where each
stands, it has its own CHOICE line and its own DELEGATED line:
- near the top: SPEC is the rule if the two disagree;
- section 3: the job.log check;
- section 4.1: the failed-upload refusal and its ACCEPT_ABSENT rows;
- section 4.7: the one hand edit to launches.json;
- section 4.7: the per-stage copies in runs/fr1b/inputs_<stage>/;
- section 4.9: the route for a gate change after the freeze;
- section 8: the root-login duty for the supply and extension questions.

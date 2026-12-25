# FR-1b deviations from PRESPEC.md (sha256 ef9138c8f4e0d2c93dfc810a976acb724dc981b81b58d8270d8bb99cceb68181)

Each table row: what differs, when it was found, and whether any FR-1b data had been read. PRESPEC.md section 9
binds twelve files, and this header names each one. A table row records a difference that was found. It doesn't let
the gate or the launcher run on a changed file.
- After the freeze, PRESPEC.md can't change, and neither can these four files in experiments/fr1b_benign_degrade/:
  GATES.md, plan.json, launch_fr1b_aws.py and fr1b_job.py. The gate refuses every verdict and census while one of
  them isn't at its section 9 value, and a --submit refuses a --commit where one isn't (GATES.md section 4.9). A
  change found later still gets a dated table row here, never an edit to PRESPEC.md (its freezing paragraph), but the
  gate keeps refusing. The main session decided on 2026-12-13 that these four get no route. If one must change
  before any launch, the main session freezes a new PRESPEC version under a new commit pair and records it here.
  After any launch, the stage stops and the change goes to the author.
- Section 9's other seven files are FR-1's or shared, and they can't change either. They are
  experiments/fr1_lrspike/fr1_job.py, screen_read.py and sealed_step.py, experiments/e1_event.py,
  experiments/event_candidates/sustained_drop_v2.py, experiments/e1b_offline_gate.py and
  flightrecorder/repro/twin_gate.py. The gate refuses while one differs. If one is ever found to differ, that's a
  table row too.
- Only experiments/fr1b_benign_degrade/yield_gate.py has a route: the GATE_SHA256 line below, which the gate reads.
  A change to it gets a table row and that line, both before the gate runs.
- Once a run has launched, no file the launcher compares at --commit can change, except yield_gate.py under that
  line. Those are the files it runs or reads at --commit, PRESPEC.md, PRESPEC.sha256, GATES.md and plan.json among
  them, and the job's import closure at each launch commit. A --submit refuses a --commit whose bytes differ from an
  earlier launch commit's, and the gate compares the same files at every launch commit. This file is read at
  --commit but not compared, so a line can go in after a launch.

The gate looks at every line of this file and uses two kinds, GATE_SHA256 lines and ACCEPT_ABSENT lines. Each stands
alone on its line, outside the table below. The gate's messages call such a line a row. Here "table row" means a row
of the table, and "line" means one of these two kinds.

In this header each form is shown in backticks with placeholders, so the gate reads none of it. A real line is
written bare, from its first character, with real values. A GATE_SHA256 line in backticks isn't one, so the gate
finds no line naming its SHA-256 and refuses. An ACCEPT_ABSENT line in backticks is a line that tries to be one and
isn't, so the gate refuses. The gate splits this file into lines at LF only, with CRLF read as LF. Since 2026-12-18
the launcher splits it the same way (the main session's decision), so the two read the same lines.

A change to yield_gate.py needs one GATE_SHA256 line of its own (GATES.md section 4.9), in this form:

`GATE_SHA256 <64 lowercase hex> <YYYY-MM-DD> <reason>`

The hex is the changed yield_gate.py's LF SHA-256. The date is the day of the change, a real date. It can't be
before the freeze day, the UTC date of the time on PRESPEC.sha256's line, or after the day the gate runs (UTC). The
reason says what changed and whether any FR-1b data had been read. One line per change, beside its table row. Two
lines naming the same SHA-256 make the gate refuse. While a line is in use, the gate refuses unless this file and the
changed yield_gate.py each equal their blob at HEAD. So commit both, this file with the line, before the gate runs.

A GATE_SHA256 line in use is a recorded departure from PRESPEC.md, like every table row here. The departure includes
the key "gate_deviation", which the verdict and the census then carry with the line as written, its trailing blanks
and line ending dropped. PRESPEC.md section 6's census key list doesn't name it. So GATES.md's top CHOICE, that SPEC
is the rule, doesn't apply to that key (GATES.md section 4.9).

A failed upload needs one ACCEPT_ABSENT line per run, which the gate reads too (the main session's decision of
2026-12-13, widened on 2026-12-18; GATES.md sections 4.1 and 4.9), in this form:

`ACCEPT_ABSENT <run_id> <YYYY-MM-DD> <reason>`

The gate refuses a launched run whose status copy says "s3_job_log": "absent" while its rc is an integer or
"stalled", or while its rc is "interrupted" and its step is an integer. It also refuses one whose status copy says
"s3_result_json": "absent" while its rc is 0. Since the main session's decision (e) of 2026-12-18 it refuses one
whose status copy says "s3_result_json": "absent" at any rc while its collected job.log has a line that starts "FR1
ABORT during training, partial result written: " labelled lr-check-setup or lr-check. From that line it keeps only
the label (GATES.md section 3). PRESPEC.md section 3 imports FR-1's rule that the gate keeps only the largest STEP
index from job.log. So GATES.md's top CHOICE, that SPEC is the rule, doesn't apply to this read either (GATES.md
section 4.9). Since its decision (f) it also refuses one whose status copy says rc "lost" with "s3_result_json":
"present" and "s3_job_log": "absent". Since its decision (h) it also refuses one whose status copy says
"s3_result_json": "present" at any rc while its collected result.json is unreadable. That means screen_read.load
can't read the file as UTF-8 JSON that holds an object. From that file the gate keeps only whether load read it. The
first four readings each mean a file the job wrote didn't reach S3. The last means the job's result.json reached S3
cut short or empty, after a kill or a failed write while the job wrote it. The refusal holds unless this file holds
that run's line. With the line, the run is classed as it would be without the check, and the verdict and the census
record the line under "accepted_absent". GATES.md section 4.1 names the readings that need no line though S3 lacks a
file, the cases left. Other than by losing a build failure, a failed job.log or result.json upload can change the
yield decision without the author seeing it in only one of them. That's a lost run with neither file in S3, which the
gate can't tell from an instance that went down mid-run. There a run that had reached STEP 101 or more drops out of
its condition's scored runs and mean hours. So the decision can change in any direction. For example, dropping a
scored lost run whose hours are a bound, not a measured end, can make that condition's cost measured (GATES.md
section 4.5's (d)). A STOP AND ASK under PRESPEC.md section 5's third rule can then turn into SUPPLY. A build
failure, and with it the STOP AND ASK that PRESPEC.md section 5's first rule gives, can be lost unseen in each of
them, as GATES.md section 4.1 says. It's a refusal, not a decision rule: PRESPEC.md section 5's rules 1 to 5 don't
change.
- The line is one whole line from its first character, with single blanks between its fields: the run id as one
  word, a real date and a reason.
- The date is the day the line is written. It can't be before the freeze day or after the day the gate runs (UTC).
- One line per run. Two lines for one run make the gate refuse. So does a line naming a run with no such failed
  upload: a run of a stage the verdict or census doesn't cover, a run with no launch record, or a run whose status
  copy and collected files show none of the readings above.
- The census refuses when its lines for yield runs aren't the verdict's. So a yield run's line goes in before the
  verdict runs, and a supply or extension run's line only after that stage's runs exist.
- While a line is in use, the gate refuses unless this file equals its blob at HEAD. So commit this file with the
  line before the gate runs.
- "accepted_absent" lists the lines in use, each as written with its trailing blanks and line ending dropped, in
  this file's order. PRESPEC.md section 6's key list doesn't name it either, so GATES.md's top CHOICE doesn't apply
  to it.
- A line whose first word, after any blanks or the Markdown marks >, *, |, - and the backtick, is ACCEPT_ABSENT
  followed by an FR-1b run id tries to be such a line. If it isn't a valid one, the gate refuses. A line with any
  other start, such as a numbered or + list item or a heading, isn't read at all. It gives its run no line, so that
  run's refusal stands.
- An ACCEPT_ABSENT line gets no table row of its own. The gate needs only the line.

CHOICE (made after the data): an ACCEPT_ABSENT line gets no table row. Reason: with the line, the run is classed as
PRESPEC.md section 4 says, so nothing differs from PRESPEC.md, and the line already gives the run, the date and why.
DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

| # | Found (UTC) | What differs | FR-1b data read before it was found? | What it changes in the gates, runs or read |
|---|---|---|---|---|
| 1 | 2026-12-22T15:25Z | Supply's recorded spend passes its USD 101 line (note 1) | Yes, the census only | None |
| 2 | 2026-12-23T08:50Z | Unlaunched extension runs may run later, off the census (note 2) | Not extension's | None |
| 3 | 2026-12-25T00:28Z | Launch gate checked by hand after every launch: no stage met it (note 3) | Yes | None |

Note 1 (row 1). PRESPEC.md section 8 makes spend past a stage line a deviation reported after the fact, inside the
hard figure. The supply census (runs/fr1b/cells_supply.json, SHA-256
991de140b37191fc04bfca81ef14a25d1c40335979995ada21b8d27f52c5cf20) gives the supply stage's 30 instances 72.82 hours
at most, all from the bound. That's USD 135.52 at the g6e.xlarge list price, or USD 136.69 at section 8's USD 1.877111
an hour with the disk and the IPv4 address. It's past the USD 101 line (54.0 instance-h) and inside the USD 212 hard
figure.

The upper figure is loose. The AWS login lapsed at about 09:55Z, while the second submit's 12 instances ran, and the
author signed in again by 15:08Z. By then EC2 no longer listed those instances, so no status read saw them end, and
the launcher counted each at its 3.75 h timer limit: 45.00 h for the 12, against a lower bound of 6.19 h. The first 18
are counted at 27.82 h. Each of the 12 runs' last status.json time is 0.97 to 1.25 h after its launch record (the
first 18: 1.05 to 1.42 h). So all 30 come to about 35.3 hours before boot and shutdown minutes, about USD 66 at list,
which is inside the line. Every run finished at step 400 with rc 0, well inside its 180 min timeout.

Nothing changes in the gates, the runs or the census, and the hours stay as recorded. The stage's chat found this
after the census, from the census's hour fields. The author asked for this row ("Write the row", 2026-12-22, the
answer button to a question in that chat).

Note 2 (row 2). On 2026-12-23 at about 08:40Z the author wrote "We can wait and then run them afterwards" to the
question "If AWS has no machines for some runs, should I accept them as not run, or ask you first?". The stage's chat
told them that FR-1b's launcher can't do that: section 8 makes a run with no launch record not run once its stage can
take no more submits, the 24 h window and the submit cap are in launch_fr1b_aws.py and plan.json, which section 9
binds with no route, and a compared file that changes after a launch leaves runs from both commits unscorable. To "If
some runs miss the window, should I plan a separate follow-up batch, or leave them as not run?" they answered "Yes, a
follow-up batch" (about 08:47Z, the answer button).

These rules are fixed now, while the extension can still take submits and before any extension result is read. The
yield verdict and the supply census had been read. The extension's 8 finished runs have been read only through
--status (state, step, rc and status times).

(a) Which runs: exactly the extension run ids that are not run under section 8 when the extension can take no more
submits. No other run goes in, and none is chosen or dropped for anything it shows.

(b) How: the same plan.json rows (condition I2, the same tasks and seeds), fr1b_job.py at its section 9 value, one
g6e.xlarge on demand each, and section 8's per-run and per-instance limits. A separate launcher copy in its own folder
launches them, never launch_fr1b_aws.py, and writes nothing to runs/fr1b/launches.json or submits.json. So no file the
gate or the launcher compares changes.

(c) When: after the extension census, on the author's own yes naming the runs and the cost. That spend is outside the
extension's USD 191 line and USD 402 hard figure.

(d) Reading: the extension census runs as section 8 says, on the extension's launched runs only, and stays the
pre-specified result. The follow-up runs get the same section 4 class, health and cell label, and are reported beside
the census as a supplement, with the combined counts labelled not pre-specified. The sealing rule (PRESPEC.md:148)
applies to them unchanged.

Nothing changes in the gates, the runs or the census. If every extension run id gets a launch record inside the
window, there's no follow-up and this row has no effect.


Note 3 (row 3). The review of 2026-12-21 asked for one launch gate before every paid stage. Its five lines were
drafted on 2026-12-22 as a private note that no launcher reads (launch_gate/LAUNCH_GATE_DRAFT.md in the private
response folder), and they never bound FR-1b's launcher. These lines were checked by hand on 2026-12-25, after
every FR-1b launch, when the censuses and the later detector test's result had been read. Each cell below says what
was true when that stage launched. As the draft says, an unknown counts as no. The author asked for this check ("Lets
do these", 2026-12-25, to a list that named it).

| Stage, launched | 1 C24 read | 2 Spec frozen | 3 Scorer valid | 4 Threshold holds | 5 Baseline learns |
|---|---|---|---|---|---|
| Yield, 2026-12-22 04:33Z to 04:43Z | no | no | no | no | no |
| Supply, 2026-12-22, after the author's yes at about 06:39Z | no | no | no | no | no |
| Extension, from 2026-12-23 | no | no | no | no | no |

1. C24 read. The draft asks for C24's analysis and its supplement to have run once, the author to have the result,
   and a log row saying so. C24's main output was read before the yield launched, but the decision log has no row
   saying the author had seen it before any of these launches. The supplement had stopped on a code error before the
   yield launched, and its rerun's output was committed at 04:44Z (9366904), a minute after the yield's last launch.
2. Spec frozen. The draft asks for the spec committed alone with its SHA-256 before the code, and timestamped. The
   first two held: PRESPEC.md was committed in c43cc4a with GATES.md, plan.json and approvals.json and no code, 15
   seconds before the code's commit (d6e3fbc), and PRESPEC.sha256 gives its LF SHA-256 and the time
   2026-12-22T00:57:45Z. The third didn't. The one timestamp receipt, GATES.md.ots, covers GATES.md, and GATES.md
   doesn't hold PRESPEC.md's hash, so PRESPEC.md has no receipt of its own. Whether that receipt is confirmed in
   Bitcoin wasn't checked.
3. Scorer valid. The line asks for the planted control and the neutrality gate, which check a detector's scorer.
   FR-1b's stages score no detector: the gate classifies runs by the strict and lenient oracles alone, through E1b's
   registered event code at the SHA-256 values section 9 binds, and it refused unless each file was at its value. The
   draft said this needs a written exemption for FR-1b. None was written before the launches, so the line was no.
   This note is that exemption, written after the fact. The later test on these runs' detector fields
   (experiments/c14b_fr1b_detectors/, frozen at 255fd19) ran its own checks first.
4. Threshold holds. The same: FR-1b sets no alarm threshold, and no exemption was written before the launches. The
   later test used E1b's registered thresholds unchanged.
5. Baseline learns. The line's evidence is baseline_learns.py's output. The draft proposed taking E1b's registered
   twins as that evidence for E1b's recipe on E1b's tasks, which FR-1b's twins use, and its table shows 47 of 48
   clearing the limits (POST HOC, from rounded figures). It also says someone has to check that by running
   baseline_learns.py on E1b's stored twins. The decision log records no such run on E1b's twins or on FR-1b's, so
   the line was no. No FR-1b run file was opened for this note.

Nothing changes in the gates, the runs, the censuses or the later test. No more FR-1b runs are planned, so this row
binds no launch.

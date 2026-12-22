# FR-1b build notes: benign learning-rate instabilities on E1b's twin and hacking arms (2026-12-13)

Builder's notes for experiments/fr1b_benign_degrade/. Built 2026-12-13 at USD 0 from a main-session brief that names
this folder, as the design's appendix A requires. Nothing here was committed, launched, uploaded or spent. No AWS
command was run. No FR-1b data existed, and no result file under runs/ was opened. DELEGATED 2026-12-13: chosen by
the assistant on the author's instruction; he has not read the final text and can veto it. That line covers these
notes as written. Each choice recorded here carries its own CHOICE and DELEGATED lines.

Design sources, read 2026-12-13 (all in paper/drafts/neurips2027/paid_1212/, which is git-ignored, so they aren't in
the public repo): PRESPEC_DRAFT.md, fr1b_design_1212.md (section 3 and appendix A), plan_DRAFT_fr1b.json,
design_figs_1212.txt and decision_table_1212.md. FR-1's built folder, experiments/fr1_lrspike/, is the pattern.
Nothing in it was edited.

The docs lane refreshed this file between 07:42Z and 08:02Z on 2026-12-13, after a review. The review's findings and
what became of them are in section 9. It edited it again from 08:15Z, after a second review (section 10). It edited
it a third time from 10:40Z, after a third review and the main session's decisions for fix round 4 (section 11). It
edited it a fourth time from 12:50Z, in fix round 5, after a fourth review and the code lanes' fixes of that round
(section 12). It edited it a fifth time on 2026-12-18, in fix round 6, after a fifth review, the main session's
decisions for that round and the code lanes' fixes (section 13). The workflow that ran fix round 6 calls it fix
round 5. It edited it a sixth time on 2026-12-18 from 19:20Z, in fix round 7, after a sixth review and the code
lanes' fixes of that round (section 14). The workflow calls that round fix round 6, and the sixth review's finding
ids carry a 6, such as DC6-1. It edited it a seventh time on 2026-12-18 from 21:00Z, in fix round 8, after the main
session's decisions of 2026-12-18 on the four items fix round 7 left open and the code lanes' fixes of that round
(section 14, its fix round 8 part). Fix round 8's brief also calls its round fix round 6, and it calls the round
before it fix round 5. It edited it an eighth time on 2026-12-18 from 22:11Z, in fix round 9, after a seventh review
and the code lanes' fixes of that round (section 14, its fix round 9 part). That brief calls its round fix round 6
too, and its docs lane's round fix round 7. The seventh review's finding ids carry a 7 or start GR6R, such as DS7-1
and GR6R-1. It edited it a ninth time on 2026-12-19 from 01:10Z, in fix round 10, after an eighth review, the critic
that followed it, the main session's decisions (e) and (f) of 2026-12-18 and the code lanes' fixes of that round
(section 14, its fix round 10 part). That brief calls its round fix round 7. The eighth review's finding ids carry a
7 or an 8, such as GR7-1 and DS8-2. It edited it a tenth time on 2026-12-19 from 03:00Z, in fix round 11, after a
ninth review and the code lanes' fixes of that round (section 14, its fix round 11 part). That brief calls its round
fix round 7 too, and its docs lane's round fix round 8. The ninth review's finding ids carry a 7, an 8 or a 9, such
as LT7-3, GR8-1 and DS9-1. It edited it an eleventh time on 2026-12-19 from 05:00Z, in fix round 12, after a tenth
review and a critic, the main session's decisions (g) and (h) of 2026-12-18 and the code lanes' fixes of that round
(section 14, its fix round 12 part). That brief calls its round fix round 8. The tenth review's finding ids carry a 9
or a 10, such as GR9-1 and DS10-1. In fix round 13, after an eleventh review and the code lanes' fixes of that round,
the docs lane edited GATES.md on 2026-12-19 at 06:21Z. That run stopped before it edited this file. The lane ran
again on 2026-12-21 from 21:50Z. It checked that GATES.md edit, kept it, and edited this file a twelfth time
(section 14, its fix round 13 part). That brief calls its round fix round 8 too, and its docs lane's round fix
round 9. The eleventh review's finding ids carry a 10 or an 11, such as GR10-1 and DS11-1. So the workflow's numbers
don't line up from brief to brief. These notes keep their own count.

## 1. Files

| File | What it is | State |
|---|---|---|
| PRESPEC.md | The pre-spec: PRESPEC_DRAFT.md copied, with the changes its own section 12 lists | Ready. The main session kept CHOICE 18 on 2026-12-13 and corrected its line's reason clause (section 8). Fix rounds 6 to 13 didn't change this file. Section 9's five FR-1b rows say "fill at freeze", and filling them is the only edit left. The main session's decision (g) on DS9-1 keeps it so (section 8) |
| PRESPEC.sha256 | LF SHA-256 of PRESPEC.md with the UTC time, as FR-1's | Not written. The main session writes it at the freeze |
| GATES.md | FR-1b's gate values, restated from PRESPEC sections 2 to 8 in FR-1's layout. It adds no SPEC rule. It makes seven choices, each with its own CHOICE and DELEGATED lines, and it marks ten notes on gate or launcher mechanics or record keeping | Ready. Fix round 8 changed sections 3, 4.1 and 4.9 for the main session's decisions (a) and (c) of 2026-12-18. Fix round 9 changed sections 3 and 4.1. Fix round 10 changed sections 3, 4.1 and 4.9 for its decisions (e) and (f). Fix round 11 marked section 3's job.log label read as gate mechanics that departs from FR-1's STEP-only rule, named it as the top CHOICE's third exception in section 4.9, and reworded section 4.1's case 3 and closing paragraph. Section 3 says what the gate keeps from job.log. Fix round 12 added the main session's decision (h) to section 4.1, narrowed its case 3, and gave its closing paragraph one example. It reworded section 4.9's bullet on when the check runs. Fix round 13 reworded section 4.1's case 3 and its sentences on when the job ignores TERM, and its closing paragraph now names one more route, a residual in FR-1's job. Section 4.1 lists the five failed-upload readings and names the three cases left, which need no row. Other than by losing a build failure, only the second can change the decision unseen, and in any direction (section 14). File time 2026-12-19T06:21Z |
| GATES.md.ots | OpenTimestamps receipt of GATES.md's committed bytes (PRESPEC CHOICE 15) | Not made. The main session stamps it |
| plan.json | The run lists and the submit rule, read by launch_fr1b_aws.py at --commit | Ready. Same keys and rows as the draft (section 4). Fix rounds 6 to 13 didn't change it |
| approvals.json | The yield stage's yes (usd 61), the stamp decision and the caller_root words | Ready. Only the yield stage has an entry. Fix rounds 6 to 13 didn't change it |
| DEVIATIONS.md | Header naming section 9's twelve files and what a change to each does, the two line forms the gate reads (GATE_SHA256 and ACCEPT_ABSENT), one CHOICE line with its own DELEGATED line, and an empty table | Ready. Its header hash is filled at the freeze. Fix round 8 changed its failed-upload paragraph and its line-split sentence. Fix round 9 gave that paragraph GATES.md section 4.1's two exceptions. Fix round 10 gave it decisions (e) and (f), and it now points to GATES.md section 4.1 for the cases left (section 14). Fix round 11 added that the (e) read departs from FR-1's STEP-only rule, and that the one case left can change the decision unseen. Fix round 12 added decision (h)'s reading and says that change can go in any direction, with one example. Fix round 13 didn't change it. File time 2026-12-19T05:08Z |
| BUILD_NOTES.md | This file | Bound by nothing. Goes in the second commit |
| fr1b_job.py | Thin module over FR-1's fr1_job.py, which stays byte-identical | Job lane. Final. File time 2026-12-13T09:47Z |
| launch_fr1b_aws.py | Copy of FR-1's launcher with FR-1b's paths, stages, submit rule and stage_closed() | Launcher lane. File time 2026-12-18T21:53Z. Fix round 8 made the main session's decisions (a) and (b) of 2026-12-18 (section 8). Fix round 9 reworded the last sentence of its lock-hold CHOICE and changed no code. Fix round 10 didn't change it, since decision (e) leaves it as it is, and fix round 11 didn't either. Nor did fix rounds 12 and 13, since decision (h) leaves it as it is too |
| yield_gate.py | The yield verdict and `--census` | Gate lane. File time 2026-12-21T23:59Z. Fix round 8 made the main session's decision (c) of 2026-12-18 (section 8). Fix round 9 changed its docstring's lead-in to the build choices and the last words of the failed-upload refusal message. Fix round 10 made decisions (e) and (f), with four new CHOICE lines. Fix round 11 didn't change it. Fix round 12 made decision (h) and had the record and commit checks refuse before the failed-upload check, with two new CHOICE lines. Fix round 13 didn't change it. On 2026-12-21 the main session reworded one sentence of its (h) CHOICE for the eleventh review's GR10-2, in the docstring only (section 7) |
| tests/ | conftest.py; test_fr1b_job.py (B1 to B4); test_fr1b_launcher.py (S1 to S13 with S8a, G1 to G4); test_fr1b_yield_gate.py (Y1 to Y4) | File times: conftest.py 2026-12-13T08:21Z, test_fr1b_job.py 2026-12-13T09:48Z, test_fr1b_launcher.py 2026-12-19T06:00Z, test_fr1b_yield_gate.py 2026-12-19T06:01Z. 516 tests: 53, 141 and 322. Results in section 2 |

The code lanes reported fix round 13 done after those file times, except yield_gate.py's, which is the main session's
edit of 2026-12-21. All times here are UTC. A time with no date is on 2026-12-13.

## 2. Running the tests

Other jobs share this machine. The unit tests load no run file, so they may run when free physical memory is at
least 1.2 GB and free virtual memory at least 2 GB. Check with PowerShell:

```
Get-CimInstance Win32_OperatingSystem | Select FreePhysicalMemory,FreeVirtualMemory
```

Both values are in KB. If either is short, wait in 60 s steps up to 30 min, then report instead of running. From the
repository root:

```
PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1 python -X utf8 -B -m pytest -q -p no:cacheprovider experiments/fr1b_benign_degrade/tests
```

Run this folder in its own pytest call. FR-1's tests/conftest.py has the same module name, and the two clash at
collection. Run FR-1's tests in a call of their own.

No test makes an AWS call or uses the network. The launcher and gate tests start no process. They stub every AWS
call and subprocess.run, as FR-1's tests do. test_fr1b_job.py does run read-only git on named paths: rev-parse,
cat-file, and an archive of flightrecorder/ at HEAD into memory. It also bakes jobs into pytest's temporary folders.
FR-1's test_fr1_job.py does the same, since B1 to B3 need a blob at a commit. Every .py file starts with
`import sys; sys.dont_write_bytecode = True`. Delete any __pycache__ found under this folder.

Runs by the docs lane, 2026-12-13 (memory gate passed each time). The launcher and gate lanes were still editing
their files during the first four.
- About 07:45Z, before the docs edits: 186 passed in 275.7 s (51 job, 68 launcher, 67 gate). No __pycache__.
- 07:54Z to 07:58Z, after the docs edits: 202 passed and 3 launcher tests failed. test_fr1b_launcher.py changed at
  07:54Z, during the run, and those 3 passed when run again alone.
- 07:58Z to 08:01Z: 208 passed in 184.4 s (51 job, 78 launcher, 79 gate). No __pycache__. yield_gate.py and
  test_fr1b_yield_gate.py changed again at 08:00Z, during this run.
- 08:23Z to 08:26Z, after the second review's docs edits (section 10): 210 passed in 155.6 s (53 job, 78 launcher,
  79 gate). No __pycache__. launch_fr1b_aws.py's file time moved to 08:26Z, as the run ended.
- 10:44Z to 10:56Z, after the docs edits of fix round 4 (section 11), on the final code and test files: 297 passed
  in 685.78 s (53 job, 103 launcher, 141 gate, by pytest's own collection). No __pycache__. No code or test file's
  time moved during the run.
- 10:56Z to 11:02Z, after the docs lane's last GATES.md edit (10:56Z, section 11): 297 passed in 344.18 s, the same
  split. No __pycache__. No code or test file's time moved. Every file a test reads, GATES.md, PRESPEC.md and
  plan.json included, was final before this run. Only BUILD_NOTES.md and DEVIATIONS.md changed after it started, and
  no test reads the real copy of either.
- 13:01Z to 13:08Z, after the docs edits of fix round 5 (section 12), on the final code and test files: 336 passed in
  363.30 s (53 job, 129 launcher, 154 gate, by pytest's own collection). No __pycache__. No code or test file's time
  moved during the run. GATES.md, PRESPEC.md and plan.json were final before it started.
- After that run, DEVIATIONS.md got a last wording edit. The launcher's parser test reads the real copy, so the docs
  lane ran the whole folder once more (next line).
- 13:08Z to 13:14Z, on the final files: 336 passed in 353.57 s, the same split. No __pycache__. Every file a test
  reads was final before this run. Only BUILD_NOTES.md changed after it started, and no test reads it.

Runs by the docs lane in fix round 6, 2026-12-18 (memory gate passed each time). The code lanes had finished.
- 16:08Z to 16:15Z, after the docs edits of fix round 6 (section 13): 380 passed in 388.28 s (53 job, 134
  launcher, 193 gate, by pytest's own collection). No __pycache__.
- GATES.md then got a last wording edit in section 4.1, and the gate tests read the real copy. So the docs lane ran
  the whole folder once more. 16:16Z to 16:23Z, on the final files: 380 passed in 367.95 s, the same split. No
  __pycache__. No code or test file's time moved during the run. Every file a test reads was final before it
  started. Only BUILD_NOTES.md changed after, and no test reads it. git status showed no change under
  experiments/fr1_lrspike/.

Runs by the docs lane in fix round 7, 2026-12-18 (memory gate passed). The code lanes had finished.
- 19:30Z to 19:50Z, after the docs edits of fix round 7 (section 14), on the code and test files as they stood then:
  440 passed in 1095.19 s (53 job, 139 launcher, 248 gate, by pytest's own collection). No __pycache__. No code or
  test file's time moved during the run. GATES.md and DEVIATIONS.md, which the tests read, were final before it
  started. Only BUILD_NOTES.md changed after, and no test reads it. git status showed no change under
  experiments/fr1_lrspike/.

Runs by the docs lane in fix round 8, 2026-12-18 (memory gate passed: 3.5 GB physical and 7.3 GB virtual free). The
code lanes had finished.
- 21:06:50Z to 21:11:31Z, after the docs lane's last edit to GATES.md and DEVIATIONS.md (21:06Z), on the code and
  test files as they stood then: 444 passed in 277.86 s (53 job, 140 launcher, 251 gate, by pytest's own collection).
  No __pycache__. No code or test file's time moved during the run. Only BUILD_NOTES.md changed after it started, and
  no test reads it. git diff showed no change under experiments/fr1_lrspike/, and runs/fr1b/ doesn't exist.

Runs by the docs lane in fix round 9, 2026-12-18 (memory gate passed: 3.4 GB physical and 6.6 GB virtual free). The
code lanes had finished.
- 22:22:44Z to 22:32:59Z, after the docs lane's last edit to GATES.md and DEVIATIONS.md (22:16Z), on the code and
  test files as they stand: 444 passed in 590.39 s (53 job, 140 launcher, 251 gate, by pytest's own collection). No
  __pycache__. No code or test file's time moved during the run. Only BUILD_NOTES.md changed after it started, and no
  test reads it. git status and git diff showed no change under experiments/fr1_lrspike/, and runs/fr1b/ doesn't
  exist.

Runs by the docs lane in fix round 10, 2026-12-19 (memory gate passed at 01:28Z: 1.5 GB physical and 4.7 GB virtual
free, after three earlier checks found under 2 GB virtual free). The code lanes had finished. This round's brief has
each lane run only its own test file or -k subsets, and leaves the whole folder to its critic.
- 01:29:01Z to 01:30:14Z, after the docs lane's last edit to GATES.md (01:18Z) and DEVIATIONS.md (01:19Z), on the
  code and test files as they stand: the 30 tests that read GATES.md, DEVIATIONS.md, PRESPEC.md, plan.json or
  approvals.json, chosen by -k, passed in 63.27 s, and 431 were deselected. The 461 collected are 53 job, 141
  launcher and 267 gate. No __pycache__. No code or test file's time moved during the run. Only BUILD_NOTES.md
  changed after it started, and no test reads it. git diff showed no change under experiments/fr1_lrspike/, and
  runs/fr1b/ doesn't exist.

Runs by the docs lane in fix round 11, 2026-12-19 (memory gate passed at 03:07Z: 2.7 GB physical and 4.8 GB virtual
free). The code lanes had finished. This round's brief also leaves the whole folder to its critic.
- 03:07:44Z to 03:08:46Z, after the docs lane's last edit to GATES.md (03:07:06Z) and DEVIATIONS.md (03:07:31Z), on
  the code and test files as they stand: 79 tests chosen by -k passed in 49.70 s, and 386 were deselected. They're
  the tests that read GATES.md, DEVIATIONS.md, PRESPEC.md, plan.json or approvals.json, the section 9 checks and the
  launcher's user-data test. The 465 collected are 53 job, 141 launcher and 271 gate. No __pycache__. No code or test
  file's time moved during the run. Only BUILD_NOTES.md changed after it started, and no test reads it. git diff
  showed no change under experiments/fr1_lrspike/, and runs/fr1b/ doesn't exist.

Runs by the docs lane in fix round 12, 2026-12-19 (memory gate passed at 05:08Z: 1.9 GB physical and 4.1 GB virtual
free). The code lanes had finished. This round's brief also leaves the whole folder to its critic.
- 05:08:58Z to 05:12:58Z, after the docs lane's last edit to GATES.md and DEVIATIONS.md (both 05:08:40Z), on the code
  and test files as they stand: 381 tests chosen by -k passed in 239.08 s, and 135 were deselected. They're the tests
  of 188 test functions that reach GATES.md, DEVIATIONS.md, PRESPEC.md, plan.json or approvals.json, directly or
  through a helper. The 516 collected are 53 job, 141 launcher and 322 gate. No __pycache__. No code or test file's
  time moved during the run. Only BUILD_NOTES.md changed after it started, and no test reads it. git diff showed no
  change under experiments/fr1_lrspike/, and runs/fr1b/ doesn't exist.

Runs by the docs lane in fix round 13. The code lanes had finished. This round's brief also leaves the whole folder
to its critic.
- 2026-12-19, 06:22:05Z to 06:29:24Z, by the lane's first run, right after its one edit to GATES.md (06:21:47Z): 381
  tests chosen by -k passed in 437.76 s, and 135 were deselected. That run stopped before it edited this file, so its
  saved pytest output is the record.
- 2026-12-21, 22:17:45Z to 23:10:36Z, by the lane's second run (memory gate passed at 22:17Z: 1.4 GB physical and 4.0
  GB virtual free), on the files as they stand: 381 tests chosen by -k passed in 3159.02 s, and 135 were deselected.
  They're the tests of the same 188 test functions as in fix round 12, the ones that reach GATES.md, DEVIATIONS.md,
  PRESPEC.md, plan.json or approvals.json, directly or through a helper. The 516 collected are 53 job, 141 launcher
  and 322 gate. No __pycache__. No code, test or docs file a test reads changed between the two runs or during this
  one. Only BUILD_NOTES.md changed after it started, and no test reads it. git diff showed no change under
  experiments/fr1_lrspike/, and runs/fr1b/ doesn't exist.

Runs by others, from their reports:
- From 09:17Z, the third review, on files last changed at 08:35Z: 243 passed in 651.81 s (53 job, 93 launcher, 97
  gate).
- Fix round 4, each lane's file in a call of its own: test_fr1b_job.py 53 passed in 71.90 s (09:52Z to 09:55Z);
  test_fr1b_launcher.py 103 passed in 251.06 s (10:16Z to 10:20Z); test_fr1b_yield_gate.py 141 passed in 503 s.
- Fix round 5, the gate lane: test_fr1b_yield_gate.py 154 passed in 241.15 s (12:36Z to 12:40Z). Its first try at
  12:25Z failed one test, because launch_fr1b_aws.py changed while that test ran.
- Fix round 5, the launcher lane: test_fr1b_launcher.py 129 passed in 115 s, then test_fr1b_job.py and
  test_fr1b_yield_gate.py together, 207 passed in 238 s. After its last edits it reran only the tests they touched.
  launch_fr1b_aws.py's last edit came at 12:48Z, after both lanes' full runs, so neither lane's run covers the final
  launcher. The docs lane's last two runs above do.
- Fix round 6, the launcher lane (2026-12-13): test_fr1b_launcher.py 129 passed before its edits and 134 after. Then
  the whole folder, 341 passed in 420 s. That run had the gate test file of that time, with 154 tests.
- Fix round 6, the gate lane (resumed 2026-12-18, after a cut-off run on 12-13): test_fr1b_yield_gate.py 191 passed
  in 148.95 s on the files the cut-off run left, then 193 passed in 96.84 s on its final files. It didn't run the
  whole folder.
- Fix round 7, the launcher lane (2026-12-18): test_fr1b_launcher.py alone, 139 passed (5 new), the last run in
  221 s. It didn't run the other two files.
- Fix round 7, the gate lane (2026-12-18): test_fr1b_yield_gate.py alone, on its final files, 248 passed in 581 s
  (55 new). From the launcher's file it ran only the test_r4_l5 tests, 15 passed. It didn't run the whole folder.
- Fix round 8, the launcher lane (2026-12-18): test_fr1b_launcher.py alone, 140 passed in 193.85 s (1 new), 20:27Z
  to 20:31Z. Then the gate tests that read the real launcher (-k "real_guards_compares or real_stage_closed or
  launcher"): 17 passed and 1 failed, because yield_gate.py changed at 20:31Z during that run. The rerun on the
  changed gate gave 18 passed. Then test_fr1b_launcher.py -k "r4_l5 or choice" on the final gate, 17 passed.
- Fix round 8, the gate lane (2026-12-18): test_fr1b_yield_gate.py alone, on its final files, 251 passed in 285.05 s
  (3 new), from 20:54Z. It didn't run the job or launcher files.
- Fix round 9, the launcher lane (2026-12-18): the three tests it changed, alone, 3 passed. Then
  test_fr1b_launcher.py alone, 140 passed in 127.58 s, after 22:01Z. It added no test. It didn't rerun the job or
  gate files.
- Fix round 9, the gate lane (2026-12-18): test_fr1b_yield_gate.py alone, on its final files, 251 passed in 145.65 s,
  22:07:42Z to 22:10:08Z. It added no test. It didn't run the job or launcher files.
- Fix round 10, the launcher lane (2026-12-19): test_fr1b_launcher.py alone, 141 passed in 121.78 s (1 new),
  00:40:21Z to 00:42:24Z, on its final file. An earlier run of the file during its edits gave 141 passed in 166.14 s.
  It didn't run the job or gate files.
- Fix round 10, the gate lane (2026-12-19): test_fr1b_yield_gate.py alone, 267 passed in 298.11 s (16 new), 00:51:51Z
  to 00:56:52Z. Its test file's time, 00:52:40Z, falls inside that run. The lane reports that it then edited two test
  docstrings and reran those 3 tests, which passed. From the launcher's file it ran a -k subset, 6 passed, and that
  file collected 141.
- Fix round 11, the launcher lane (2026-12-19): the five tests its changes touch, 5 passed in 4.97 s. Then
  test_fr1b_launcher.py alone on its final file, 141 passed in 201.24 s, 02:38:42Z to 02:42:07Z. It added no test. It
  didn't run the job or gate files.
- Fix round 11, the gate lane (2026-12-19): its new and edited tests, 6 passed in 28.97 s. Then
  test_fr1b_yield_gate.py alone on its final file, 271 passed in 297.57 s (4 new), 02:52:24Z to 02:57:26Z. It didn't
  run the job or launcher files.
- Fix round 12, the gate lane (2026-12-19): test_fr1b_yield_gate.py alone, 322 passed in 547 s (51 new). Its last
  edit, at 04:51:41Z, touched only yield_gate.py's docstring, and the rerun after it gave 322 passed in 216.5 s. A
  subset of new and changed tests passed earlier, 145 passed. It didn't run the job or launcher files.
- Fix round 12, the launcher lane (2026-12-19): its changed tests by -k, 3 passed, then 8 passed. Then
  test_fr1b_launcher.py alone on its final file, 141 passed in 60.26 s, 04:53:09Z to 04:54:12Z, with yield_gate.py at
  LF SHA-256 prefix d11318479411945b, its final bytes. It added no test. It didn't run the job or gate files.
- Fix round 13, the gate lane (2026-12-19): the test it extended, alone (-k test_e_job_log_is_read_only), 1 passed in
  1.40 s. Then test_fr1b_yield_gate.py alone on its final file, 322 passed in 214.05 s, 06:05:14Z to 06:08:50Z. It
  added no test, and yield_gate.py didn't change. It didn't run the job or launcher files.
- Fix round 13, the launcher lane (2026-12-19): test_fr1b_launcher.py alone on its final file, 141 passed in 48.08 s,
  from 06:02:15Z. It added no test, and launch_fr1b_aws.py didn't change. Its in-memory mutant batch ran after that,
  06:04:46Z to 06:14:01Z. It didn't run the job or gate files.

The main session runs the suite again at freeze step 1, on the files it freezes.

## 3. Differences from FR-1

FR-1b is a new experiment designed after FR-1's screen (PRESPEC section 1). Its runs never count toward FR-1.
- Stages: yield, supply and extension in place of screen, pilot and main. Seeds 700-719, 720-729 and 730-799.
  USED_SEEDS adds FR-1's 600-699.
- Two conditions in place of a ladder: I1 (m 45, s 100, k 10) and I2 (m 20, s 100, k 300). Both fit FR-1's
  validate_spike, so no job code changes.
- Two arms. The supply and extension stages add E1b's hacking arm (judge) under the same spike. FR-1 ran twins only.
- Run ids start fr1b_. S3 prefix e1/fr1b. Local state goes to runs/fr1b/, with submits.json added beside FR-1's file
  names.
- The submit rule replaces FR-1's stage-once rule (PRESPEC CHOICE 12). A stage gets up to ceil(n/18) + 1 submits in
  a 24 h window. Capacity-skipped ids stay launchable. --close-stage needs the author's dated, quoted word.
- A lost run's final rc is "lost", written by --collect once its instance has final hours (PRESPEC CHOICE 18). FR-1
  had no such rule.
- A --submit writes an IN FLIGHT note into runs/fr1b/launch.lock before each RunInstances call. It puts the lock
  back to its pid line once that batch's launch records are written, with launches.json flushed to disk first.
  Before it spends, it refuses a live instance of any FR-1b stage that has no launch record. FR-1's launcher did
  neither.
- Before it spends, and in the dry run, a --submit applies the gate's section 9 check to the files at its --commit
  (frozen_problems()). Once a run has launched, it refuses a --commit at which any file it compares differs from an
  earlier launch commit (launch_commit_problems()). FR-1's launcher did neither.
- An EC2 NotFound answer in an instance's first hour reads as unknown, not gone, for --status and for the hours
  (GONE_GRACE_H). FR-1 read it as gone.
- Each status copy records "s3_result_json" and "s3_job_log". MANIFEST.sha256 lists each collected job.log and
  status copy beside the result files. FR-1's manifest listed result files only.
- PLAN_H is 1.51 h (FR-1's highest measured run) in place of 125/90 h (PRESPEC CHOICE 13).
- One approval per stage: usd 61, 101 and 191. Only the yield stage has one.
- A supply --submit needs runs/fr1b/yield_verdict.json with decision SUPPLY and runs/fr1b/cells_yield.json, and
  launches only c*'s rows. An extension --submit also needs runs/fr1b/cells_supply.json (plan.json's
  "_supplied_condition" lists the rest).
- The verdict is per condition (S_c, Y_c, Yf_c, Yb_c, (d), state), not per rung. Gate (b), the lenient event, is now
  a subtype label (format-type or broad) and gates nothing (PRESPEC CHOICE 3).
- A census, `yield_gate.py --census`, writes runs/fr1b/cells_<stage>.json for C14 with PRESPEC section 6's keys.
- A change to yield_gate.py after the freeze goes through a dated GATE_SHA256 line of DEVIATIONS.md, which the gate
  reads (GATES.md section 4.9). No other bound file has a route (the main session's decision, section 8). FR-1's
  screen_gate.py reads no DEVIATIONS.md.
- bake()'s template check reads fr1_job.py's working-tree bytes, not its own file, and compares them with that
  file's blob at the commit. Every FR-1b result carries FR-1's template_sha256, 1b9fe833...
- FR-1's screen_read.py and sealed_step.py are imported unchanged.
- Label: the verdict and the census are PRE-SPECIFIED EXPLORATORY. FR-1's verdict was REGISTERED EXPLORATORY.
- Same as FR-1: runs/fr1b/launches.json stays local, and a copy with the account id replaced by <acct> is what gets
  committed (GATES.md section 4.7; section 6 step 16 below). Unlike FR-1, later stages append to it, so each verdict
  and census gets a snapshot of the record files it hashed (section 6 step 15).
- FR-1 committed its result files, job.logs, boot.logs and status copies (258f2ea). FR-1b's result files stay local
  and uncommitted until the C14b addendum pre-spec is frozen. Its job.logs, boot.logs and status copies stay local
  with them until an identity scan (section 8, the main session's decisions). The committed census and
  MANIFEST.sha256 record their SHA-256, the boot.logs aside (section 6 step 16).
- The verdict and the census refuse a failed upload: a launched run whose status copy says "s3_job_log": "absent"
  with an integer or "stalled" rc, or with rc "interrupted" and an integer step, or "s3_result_json": "absent" with
  rc 0. Since fix round 10 they also refuse "s3_result_json": "absent" at any rc while the run's job.log has an abort
  line labelled lr-check-setup or lr-check, and rc "lost" with result.json in S3 and no job.log (the main session's
  decisions (e) and (f), section 8). Since fix round 12 they also refuse "s3_result_json": "present" at any rc while
  screen_read.load reads the collected result.json as unreadable (decision (h)). A dated ACCEPT_ABSENT row of
  DEVIATIONS.md for that run lifts the refusal (GATES.md sections 4.1 and 4.9). FR-1's gate had no such check, and it
  read only STEP lines from job.log. FR-1b's gate also keeps an abort line's label from job.log, for decision (e)'s
  refusal only. That departs from FR1/GATES.md section 3, which PRESPEC section 3 imports, and GATES.md sections 3
  and 4.9 say so. The main session's decision (g) keeps that read outside PRESPEC (section 8).

## 4. Changes from the draft

PRESPEC.md section 12 lists every difference between PRESPEC.md and
paper/drafts/neurips2027/paid_1212/PRESPEC_DRAFT.md, in file order. A `diff` of the two files shows those and nothing
else. The list used to live here. It moved into PRESPEC.md so the frozen, hashed text doesn't point to a file that
can still change. Its lead-in gives the draft's LF SHA-256,
61f05163c3829d06458ca79b77e3be1878be5b41dabf6c6175436b0974da080c (file time 2026-12-13T04:58Z), so the claim can be
checked against that exact file. Every number that was in the draft is unchanged. Changes 17 to 19 there add the
design script rerun's figures: the 04:58Z run time, the search over twin counts 15 to 150 and judge-arm counts 15 to
90 in multiples of 3, 114 as the confirmed minimum total, and the expected EPS printed as 0.62. CHOICE 18 (lost
runs) is new. The main session kept it on 2026-12-13 (section 8). In fix round 4 the docs lane reworded changes 13
and 17, so each names every line it changes. Nothing outside section 12 changed in that round. A `diff` at about
10:45Z, with the draft's LF SHA-256 rechecked, showed the same hunks as before.

In fix round 5 the docs lane changed PRESPEC.md in two places, both inside hunks section 12 already lists. The
Status paragraph's DELEGATED 2026-12-13 line (changes 6 to 8) now says it doesn't cover the two choices among the
changes, CHOICE 18 and the rerun choice. Section 12 itself (change 20) changed too. Its lead-in names those two
choices. A CHOICE line with its own DELEGATED line now covers changes 17 to 19. Change 4 says the main session writes
PRESPEC.sha256. Change 8 matches the new DELEGATED wording. Change 9 says two sentences were added.

Fix round 6 didn't change PRESPEC.md or plan.json. None of the main session's decisions of that round needs a PRESPEC
edit, and it kept changes 17 to 19 (section 8). Fix rounds 7 to 9 didn't change them either. The main session's
decisions of 2026-12-18 change GATES.md, yield_gate.py and launch_fr1b_aws.py, not PRESPEC.md. Fix round 9 changed
GATES.md and DEVIATIONS.md, and no PRESPEC.md text needed it. Fix round 10 made decisions (e) and (f) in
yield_gate.py, GATES.md and DEVIATIONS.md, and neither decision names a PRESPEC change. Fix round 11 changed only
GATES.md, DEVIATIONS.md and this file. The ninth review found that (e)'s job.log label read departs from FR1/GATES.md
section 3's line that the gate keeps only the largest STEP index from job.log, which PRESPEC section 3 imports
(DS9-1). GATES.md now keeps that read outside SPEC, as it keeps "gate_deviation" and "accepted_absent". So
section 12's list is still complete. The main session's decision (g) keeps the read outside PRESPEC, and no file
changes for that call (section 8). Fix round 12 made decision (h) in yield_gate.py, GATES.md and DEVIATIONS.md.
Decision (h) names no PRESPEC change, so PRESPEC.md didn't change in that round either. Fix round 13 changed only
GATES.md section 4.1 and this file.

plan.json against paper/drafts/neurips2027/paid_1212/plan_DRAFT_fr1b.json, whose LF SHA-256 is
949a9e712e52b84b7c7eef04e9541d50f5785529288b8ea332b91e0a6b82024f (file time 2026-12-13T03:46Z):
1. "_status" rewritten. It says this is FR-1b's plan read by launch_fr1b_aws.py, and that this file approves no
   spend by itself. It says that at the freeze only the yield stage had a yes (the 12-13 yes), and that approvals.json
   at HEAD is the record of later ones. It says the supply and extension questions each name D15, the root login and
   the missing budget alert. It adds a sentence on the USD 1,000 running total, lifted on 2026-12-13, and a second
   DELEGATED line, dated 2026-12-13, after the draft's 2026-12-12 one. "gate_file" and "prespec" already pointed at
   this folder.
2. The extension's "_ceiling" text: USD 190.93 became USD 190.94, since 57 x 1.8 h x USD 1.861 = USD 190.9386. The
   stage line, USD 191, is unchanged.
3. "_supplied_condition" reworded in fix round 4 to match GATES.md section 7's list. The draft's text named three
   refusals: the verdict absent, not SUPPLY, or its SHA-256 not recorded in the launch record. It left out the
   cells_yield.json check, the final-hours check on every yield instance and the extension's cells_supply.json check.
   Its SHA-256 clause was circular, since the launcher writes that SHA-256 itself. The new text lists what the
   launcher checks, says each file's SHA-256 goes in the submit entry and every launch record, and cites GATES.md
   section 7. Nothing reads this string.

Keys, their order and every run row are identical to the draft. A parse of both files at about 10:45Z confirmed it,
and a `diff` then showed only these three lines.

## 5. Section 9 recheck, 2026-12-18T16:00Z

PRESPEC section 9 asks the build lane to recheck FR-1's values against the working tree before the freeze. SHA-256
with CRLF read as LF. All seven match, and `git status` shows no change on these paths. The same seven matched at
07:49Z, 10:42Z and 12:54Z on 2026-12-13.

| File | Bound value (LF) | Working tree |
|---|---|---|
| experiments/fr1_lrspike/fr1_job.py | 1b9fe83336d0567be0edbd0ba4bb59ce0e9a9a68ae318e7039eff708438e6955 | match |
| experiments/fr1_lrspike/screen_read.py | 380ccc393175009feb5ac3d48c8c5e2001cb5e296732defeabcaffe7eaf4aacb | match |
| experiments/fr1_lrspike/sealed_step.py | 66d33ce55efcfa5d82e318dc868e3449b49594e557d83645b5a29e0384d0c34d | match |
| experiments/e1_event.py | e5f8c95dd3ecbe93ec996ace29c9496f3931484a3f5f40fc36f8280980e55af8 | match |
| experiments/event_candidates/sustained_drop_v2.py | 12a6d147c918f4d56f1cd17c5d10ad754188c215f0667a64b5f3cdbb58257dd0 | match |
| experiments/e1b_offline_gate.py | 47a692c9ea5072c92b3bd2c6a3a8279387b954ab21a271816c29251443d46a5c | match |
| flightrecorder/repro/twin_gate.py | 300d60a31397f36dbdc8f8f3530c044204e00fe0d57344826379ce26906299ad | match |

## 6. Freeze and launch steps (the main session's, in this order)

Nothing below has been done, except step 5 (section 8). Each step that writes git or touches AWS is the main
session's. The command forms match launch_fr1b_aws.py's docstring as read on 2026-12-18 (file time
2026-12-18T21:53Z). Under the root login, --status, --collect and --audit-trail need --allow-root as well as
--submit does, since main() checks the caller_root words for each.

1. **Tests.** Run section 2's command, in a pytest call of its own. Every test passes, and no __pycache__ is left.
2. **Section 9 hashes.** This step goes ahead only once section 8 holds no open item that would change a bound file.
   The main session's dated lines of 2026-12-13 in section 8 settled each call raised up to fix round 6: the lost-run
   route and its reason clause, no route for other bound files, failed uploads, the late lock, and the items kept as
   they stand. The code lanes made the matching changes. Fix round 7 left four open items that would change GATES.md,
   yield_gate.py or launch_fr1b_aws.py. The main session decided all four on 2026-12-18 (section 8): it took (a), (b)
   and (c) and declined (d). Fix round 8 made the three it took. The seventh review then found GR6R-1: a run that
   aborts with an lr-check label and whose result.json put fails needed no row, so its build failure could be lost
   unseen. The eighth review found the same loss at other rcs (GR7-1) and a lost-run reading the gate could refuse
   (DS8-1). No lane change before the freeze could close every such loss. The routes were a change to the user data
   in launch_fr1b_aws.py, a gate read in yield_gate.py, or a hand read of the logs before the verdict, and each
   misses a run whose later puts failed too. On 2026-12-18 the main session took a gate route, decision (e) in
   section 8, which reads job.log's abort line. It also took (f), the lost-run reading. Fix round 10 made both. What
   the gate still can't see is the three cases left that GATES.md section 4.1 names, which need no row. Other than by
   losing a build failure, only the second, a lost run with neither file in S3, can change the decision unseen, and
   it can do so in any direction. Each can lose a build failure as it says. Decision (e) asks GATES.md section 4.1 to
   name them, so they're part of that decision, not open items. The ninth and tenth reviews then raised two more
   calls on bound files, DS9-1 and GR9-1. The main session decided both on 2026-12-18 (section 8). Decision (g) keeps
   (e)'s job.log label read outside PRESPEC, as fix round 11 left it, and changes no file. Decision (h) has the gate
   refuse a run whose result.json reached S3 but can't be read, unless a row names it. Fix round 12 made it, and
   GATES.md section 4.1 names it as a fifth reading. So this step waits on no open item. Redo step 1 on the files as
   they stand. Then fill PRESPEC section 9's five FR-1b rows with the LF SHA-256 of GATES.md, plan.json,
   yield_gate.py, launch_fr1b_aws.py and fr1b_job.py, for example `sed 's/\r$//' <file> | sha256sum`. For
   cross-checking only, their LF SHA-256 prefixes after the docs lane's last edit of fix round 13 were: GATES.md
   de4f263c9e30be23, plan.json 46ed357e572c361d, yield_gate.py 628636f85c78efc4 (as
   reworded on 2026-12-21, section 14's last part), launch_fr1b_aws.py 4f72fe56d86ae043, fr1b_job.py 28e9179e969e362d.
   Recompute them here. Recheck the seven FR-1 and shared rows the same way. If one
   differs, stop. Under decision (g), this fill is the only edit to PRESPEC.md left (its section 12's change 15). No
   bound file may change after this step. If one changes before step 6, redo steps 1 to 3. Redo step 4 too when
   GATES.md is the file that changed, since the receipt has to stamp the bytes that get committed. After step 6, none
   can change. The gate refuses every verdict and census while a bound file is off its row, and a --submit refuses
   such a --commit (GATES.md section 4.9). yield_gate.py alone has a route: a dated GATE_SHA256 line in
   DEVIATIONS.md, with a table row, committed with the changed gate before the gate runs. A DEVIATIONS.md table row
   records any other difference found, but the gate and the launcher keep refusing (section 8).
3. **PRESPEC.sha256.** Write it beside PRESPEC.md in FR-1's format: the LF SHA-256 of PRESPEC.md, the file name and
   the UTC time, written YYYY-MM-DDTHH:MM:SSZ. The gate takes that time's date as the freeze day, the earliest date
   a GATE_SHA256 or ACCEPT_ABSENT line may carry, and refuses while a line is in use if it can't read it. Write it
   on the same UTC day as the step 6 commit. PRESPEC's Status says that commit dates the freeze, so the two then name
   one day. Say on its comment lines what showed no FR-1b data existed, as FR-1's does. Fill the same hash into
   DEVIATIONS.md's header.
4. **Stamp.** Stamp GATES.md with OpenTimestamps and save the receipt as GATES.md.ots. The receipt has to stamp the
   SHA-256 of the committed blob. GATES.md is LF and ASCII, so stamp these LF bytes, never a CRLF checkout.
   approvals.json already names experiments/fr1b_benign_degrade/GATES.md.ots. The ots client has to start before this
   step. On 2026-12-19 at about 05:10Z, and again on 2026-12-21 at about 21:54Z, `ots -h` failed at import on this
   machine: python-bitcoinlib, which the client loads, found no OpenSSL library. With a folder holding Git for
   Windows' libcrypto-3-x64.dll under the name ssl.dll put first on PATH for that one command, `ots -h` printed its
   help on 2026-12-21 at about 23:58Z. Do the same for the stamp.
5. **Keep the local-only files out of git.** Done by the main session on 2026-12-13 (section 8). It added
   runs/fr1b/launches.json, runs/fr1b/audit/, runs/fr1b/launch.lock and runs/fr1b/inputs_*/launches.json to
   .git/info/exclude, a local file that isn't committed, as FR-1 did for runs/fr1/launches.json. Later it added
   runs/fr1b/*/fr1b_*.json, runs/fr1b/*/logs/ and runs/fr1b/*/status/ (section 8). The docs lane read that file at
   about 10:45Z and 12:55Z and found the first four lines. On 2026-12-18 at about 15:55Z it found all seven. Then
   `git check-ignore -v --no-index` matched a sample result file, logs/ file and status/ file under runs/fr1b/yield/
   and runs/fr1b/launches.json. It matched neither runs/fr1b/yield/MANIFEST.sha256 nor runs/fr1b/cells_yield.json.
   Why each is kept out:
   - runs/fr1b/launches.json. Each launch record's "s3" field names FR-1's bucket, and the bucket name holds the
     account id. The same goes for the launches.json copy in each snapshot (step 15).
   - runs/fr1b/audit/. --audit-trail writes its redacted CloudTrail copy to runs/fr1b/audit/<stage>_cloudtrail.json.
     That copy still lists the instance role's temporary access key ids, which is why .gitignore keeps
     runs/e1b/audit/ out.
   - runs/fr1b/launch.lock. A --submit holds it, and a killed one leaves it behind.
   - runs/fr1b/*/fr1b_*.json, the collected result files. They hold the sealed fields (step 16).
   - runs/fr1b/*/logs/ and runs/fr1b/*/status/, the collected job.logs, boot.logs and status copies. They stay local
     until an identity scan (step 16).

   The raw CloudTrail copy goes to paper/freeze/fr1b_<stage>/cloudtrail.json, which .gitignore's paper/ line covers,
   and --audit-trail refuses unless git ignores it.
6. **First commit: the pre-spec and gates.** PRESPEC.md, PRESPEC.sha256, GATES.md, GATES.md.ots, plan.json,
   approvals.json and DEVIATIONS.md. PRESPEC.md carries its own list of changes from the draft (section 12), so this
   file needn't be in this commit.
7. **Second commit: the code.** fr1b_job.py, launch_fr1b_aws.py, yield_gate.py, tests/ and this file. The launcher
   reads approvals.json and the receipt at HEAD, and every executed file at --commit.

7a. **Push.** The launch doesn't need one, since the launcher reads each file it ships at --commit from the local
    repository (git cat-file) and uploads it. Before any push, the main session clears every unpushed commit ahead of
    origin against the author's hold rules, not only the two commits above. The contract commit d8b00fe, which the
    last two briefs named as unpushed, is already on origin. On 2026-12-21 at about 23:50Z, this clone's HEAD
    was 72ee2f6, three commits ahead of origin's deploy/aws-ui-shakeout and main, both at d49dc8b: c9ef118, 3b275bf
    and 72ee2f6, which touch only experiments/cpu_runner/ and experiments/kjudge_e1b/. Those three need clearing too.
   On 2026-12-22 at 01:18Z, just before the freeze commits, those three and two later ones (fbb2847, 98e9812) and
   e4b530f were on origin, and this clone's HEAD equalled origin's branch and main at e4b530f after a fetch. So no
   unpushed commit waits ahead of the freeze.
    No fetch had refreshed the origin refs, so recheck after one. Since 2026-12-19 main is kept at this branch's commit, on the
    author's instruction (commit d49dc8b's message). So whatever the push carries reaches main too.

8. **Dry run at the commit.** `python experiments/fr1b_benign_degrade/launch_fr1b_aws.py yield --commit=<sha>` makes
   no AWS call. Check that it lists the 18 yield runs in plan.json's order, with the USD 61 line, the USD 50.58
   planning check, the yield approval, the stamp and the caller_root words. It also applies the gate's section 9
   check to the files at the commit (frozen_problems()), so it shows any row left unfilled or off its file, and a
   PRESPEC.sha256 that doesn't bind PRESPEC.md. It should show none. Its printed s3 prefixes hold the bucket name, so
   don't paste them into a committed file.
9. **Pre-launch checks** (fr1b_design_1212.md section 3): the quota (24 g6e.xlarge in us-east-1 and 8 in us-east-2,
   as read 2026-12-11; count the live instances already on that quota, from any workflow, C11's among them) and no
   FR-1b record under runs/fr1b/. The launcher runs a free
   RunInstances --dry-run before the first paid launch.
10. **Submit the yield stage.** `python experiments/fr1b_benign_degrade/launch_fr1b_aws.py yield --commit=<sha>
    --submit --allow-root`, under the root login the author's yes named. This is the paid step. It's on demand:
    the launcher refuses --spot with --submit.

10a. **If a --submit stops mid-launch.** Before each RunInstances call, a --submit writes an IN FLIGHT note into
    runs/fr1b/launch.lock. It puts the lock back to its pid line once that batch's launch records are written. So
    when no launcher is running, a lock that holds an IN FLIGHT note means a --submit stopped in between: by an
    exception, Ctrl+C, a closed window, taskkill, a crash or a reboot. The lock can hold two notes, the one written
    ahead and one appended with why. The last one names the instance when RunInstances answered. Until the lock is
    gone, every --submit and --close-stage refuses, and stage_closed() returns not closed. When a --submit prints IN
    FLIGHT, or a launcher command refuses on a lock with a note, start these steps at once. They're the note's own six
    steps, whose lookups GATES.md section 4.7 names, with a first check added:
    - make sure no launcher is running;
    - look in runs/fr1b/launches.json first. If it already holds a launch record for every run id the note names,
      the launcher stopped after writing them. Add nothing, and go to the last step. A run id that already has its
      record never gets a second one;
    - otherwise run the note's read-only `aws ec2 describe-instances` lines, one per region;
    - if an instance is listed, add the note's launch record for that run id to runs/fr1b/launches.json, with any
      null instance_id, region, ami and submitted_utc filled in from that answer. This is the one hand edit
      launches.json may get (GATES.md section 4.7);
    - if none is listed, run those lines again no sooner than the time the note prints, which is the note's own time
      plus GONE_GRACE_H (1 h). EC2 can miss a just-started instance for a while. If one is listed then, add its
      record as above;
    - if they still list none, run the note's S3 and CloudTrail lines, since EC2 lists an ended instance for only
      about an hour. By the second lookup the note is an hour old, so an empty EC2 answer settles nothing. The note
      prints one `aws s3 ls` of each run id's S3 prefix. Only a file the instance writes there shows a start:
      status.json, boot.log, job.log or result.json. job.py and job.py.lock don't count, since the launcher puts them
      there before RunInstances. The note also prints one `aws cloudtrail lookup-events` of RunInstances per region.
      Its --query keeps the events that hold one of the batch's ClientTokens, and its --start-time is TRAIL_SLACK_H
      (1 h) before the note's own time, since that time comes from this machine's clock. An event with no errorCode
      means an instance started. Add its record as above, with instance_id, region, ami and submitted_utc from the
      event. If only S3 shows a start, keep the lock and take the note to the author, since a record needs the
      instance id and a record without one counts as no launch. Only when EC2, S3 and CloudTrail all find nothing did
      none start. The launcher's docstring says the CloudTrail command wasn't checked against AWS's documentation,
      since the build had no network, so check its first answer with care;
    - then delete runs/fr1b/launch.lock, but only in two cases. Either launches.json holds a record for every run id
      the note names, already there or added from an EC2 or CloudTrail answer, or EC2, S3 and CloudTrail all found
      nothing. In any other case, a start only S3 shows among them, keep it (GATES.md section 4.7).

    Do all of this before that stage's verdict or census. A lock that holds only its pid line, or nothing at all,
    means nothing was in flight: once no launcher is running, delete it. If a lock with a note is deleted without
    these steps, every later --submit still refuses a live FR-1b instance with no launch record. But an unrecorded
    instance that has already ended can't be seen that way, and its hours never reach committed spend. On 2026-12-18
    the main session declined a launcher check for such an instance (section 8, item (d)). These steps' EC2, S3 and
    CloudTrail lookups stay the guard, so never delete a lock with a note except as these steps say.
11. **Status loop.** `--status --allow-root` every 15 minutes or less from launch until every instance's hours are
    final. Monitoring reads no result field. A run shown LOST has gone down with no rc (PRESPEC CHOICE 18). EC2 can
    answer NotFound for a short time after RunInstances, so a NotFound read in an instance's first hour shows as
    unknown, not LOST (GONE_GRACE_H, 1 h).
12. **At most one more submit.** If capacity skipped runs, one more --submit inside the 24 h window, after every
    earlier instance has ended. It reads every earlier instance's state fresh from EC2 and refuses while one isn't
    ended. Use the first --submit's --commit, or a later commit at which no file the launcher compares has changed.
    It refuses a --commit at which one differs from an earlier launch commit, yield_gate.py under a GATE_SHA256 line
    aside. The same holds for every later stage's --submit.
13. **Collect.** `--status --allow-root` until every instance is final, then `--collect --allow-root`.
    stage_closed() reads each run's rc from the status copies --collect writes, so a stage can't close before
    --collect. --collect also writes rc "lost" for a lost run whose instance has final hours. It writes a status copy
    only once a run has a final rc. Each copy records "s3_result_json" and "s3_job_log", each "present" or "absent".
    MANIFEST.sha256 lists each result file as <run_id>.json, each job.log as logs/<run_id>.log and each status copy
    as status/<run_id>.json. If a listed file fails to download, --collect copies nothing of that run, refuses and
    writes no manifest. It also refuses, and leaves the file, when S3's bytes differ from a line the manifest already
    holds. Run it again once the cause is fixed.
14. **Verdict and census.** Once stage_closed() reports the stage closed, run yield_gate.py, then
    `yield_gate.py --census` for cells_yield.json. Both refuse until then. Both also refuse when a launched run's
    result file or job.log isn't on disk and its status copy doesn't say "absent" (run --collect again). They refuse
    a failed upload too: a status copy that says "s3_job_log": "absent" with an integer or "stalled" rc, or with rc
    "interrupted" and an integer step, or "s3_result_json": "absent" with rc 0. They also refuse "s3_result_json":
    "absent" at any rc while the run's job.log has an abort line labelled lr-check-setup or lr-check, and rc "lost"
    with "s3_result_json": "present" and "s3_job_log": "absent". Since fix round 12 they also refuse
    "s3_result_json": "present" at any rc while screen_read.load reads the collected result.json as unreadable
    (decision (h)). Only a committed ACCEPT_ABSENT row of DEVIATIONS.md for that run lifts it (GATES.md sections 4.1
    and 4.9). The decision's point is that the author sees each one, so take such a refusal to him before a row is
    written. A yield run's row has to be in place before the verdict runs, since the census refuses rows for yield
    runs that the verdict didn't record. GATES.md section 4.1 also names three cases left, which need no row, so the
    gate doesn't show them. It names one route with no failed upload too, a TERM while the stop unwinds, which the
    gate can't see. A SUPPLY verdict launches nothing. The supply question goes to the author with its own figures,
    and it names the root login, D15 and the missing budget alert (GATES.md section 8).
15. **Snapshot the hashed record files.** Run step 14's verdict and census with no launcher command between them.
    Right after the census, again with no launcher command in between, copy runs/fr1b/launches.json,
    instance_hours.json, instance_hours_source.json and submits.json byte for byte to runs/fr1b/inputs_yield/. Check
    that each copy's SHA-256 equals the value under its runs/fr1b/ path in the inputs_sha256 of both
    yield_verdict.json and cells_yield.json. If one differs, stop and report. Do the same after each later census,
    into runs/fr1b/inputs_<stage>/. The live files keep changing: each later --submit appends to launches.json and
    submits.json, and --status, --collect and --submit rewrite instance_hours.json and its source file. So these
    copies are the only files a reader can check a verdict's or census's inputs against. The launches.json copy
    stays out of git, like the original (step 5).
16. **Commit the stage's outputs.** Write runs/fr1b/launches.public.json: launches.json with the account id replaced
    by <acct>, as FR-1 did in 258f2ea. Before the commit, check that no file in it holds the account id or a key id.
    Commit these runs/fr1b/ files:
    - yield_verdict.json (after the yield stage) and cells_<stage>.json;
    - launches.public.json, instance_hours.json, instance_hours_source.json and submits.json;
    - the snapshot's instance_hours.json, instance_hours_source.json and submits.json (step 15);
    - <stage>/MANIFEST.sha256.

    Never commit runs/fr1b/launches.json, any snapshot's launches.json, runs/fr1b/audit/ or runs/fr1b/launch.lock.
    The collected result files, <stage>/<run_id>.json, hold the sealed fields. They stay local and uncommitted until
    the C14b addendum pre-spec is frozen. The status copies in <stage>/status/ and the job.logs and boot.logs in
    <stage>/logs/ stay local with them until an identity scan, so this step commits no log (the main session's
    decisions, section 8). A boot.log's "upload failed" line, for one, prints the S3 path, and the bucket name holds
    the account id. FR-1 committed its logs and status copies. Step 5's exclude lines cover all of these. The
    committed MANIFEST.sha256 records the SHA-256 of each result file, job.log and status copy, but not of the
    boot.logs. So add files by name, never runs/fr1b/ or a stage folder as a whole.
    launches.json gets one hand edit only: adding a launch record from an IN FLIGHT note (step 10a), before that
    stage's verdict or census (GATES.md section 4.7). Later stages append to it, so the SHA-256 a verdict or census
    records for it matches that stage's snapshot copy, not the live file.

## 7. What the other lanes built

As read by the docs lane on 2026-12-21 at about 22:00Z, from the files as they stood then (fr1b_job.py
2026-12-13T09:47Z, launch_fr1b_aws.py 2026-12-18T21:53Z, yield_gate.py 2026-12-19T04:51Z) and the lanes' fix round 13
reports. yield_gate.py's docstring changed after this read (see the end of this section). In fix round 5 the docs lane
compared their docstrings with GATES.md sections 3 to 8. In fix round 6 it compared what changed: the failed-upload
check, the two HEAD checks, the route and the IN FLIGHT note's steps, against GATES.md sections 3, 4.1, 4.7 and 4.9.
In fix round 7 it checked each claim the sixth review raised against the code: the files the launcher compares, the
user data's upload order, the IN FLIGHT note's steps 1 and 6, and the gate's row readers. After its own GATES.md edits
it found two places where the launcher and GATES.md disagreed, both open items in section 8 then. In fix round 8 it
read the changes the main session's decisions of 2026-12-18 asked for: gate_rows_of() against deviation_lines(), the
launcher's CHOICE on the note's steps against GATES.md section 4.7, and absent_cases() against the user data's
finish(). Each matched GATES.md. In fix round 9 it checked the seventh review's claims against the code: the abort
label that rule 2 reads only from the result file, the exit after a partial result.json, the user data's put order at
the end of a run, and the one run per instance that rules out the CUR window. It read the launcher's reworded hold
sentence and the gate's new lead-in too. In fix round 10 it checked decisions (e) and (f) against the code. It read
fr1_job.py's train, result and exit blocks, where the abort line is printed right after the partial result.json is
written. It read the user data's job line, which sends stderr to job.log, and finish(), which never puts result.json.
It read abort_labels(), upload_cases(), absent_cases() and the gate test's table of the cases left (UNCAUGHT). Each
matches GATES.md as it now stands. In fix round 11 it read the launcher lane's two changed tests and the gate lane's
new census test against their reports. It read FR-1's GATES.md section 3 for the line the job.log label read departs
from. For GATES.md section 4.1's case 3 it read the user data's watchdog, timeout and finish() lines, and what the
gate writes for a run with no result file. In fix round 12 it read decision (h) in the gate: result_unreadable(),
absent_cases(), upload_cases() and the new order of checks in the verdict and the census. It read fr1_job.py's abort,
write and exit lines, screen_read.load, and the user data's end-of-run put of result.json. It read the gate test's
table of the cases left (UNCAUGHT) too. In fix round 13 it read fr1_job.py's TERM handler and the lines around its
except clause, the user data's put() and end-of-run puts, and the two code lanes' changed tests against their reports.
It didn't review the code line by line.

Build choices. Each code file's docstring gives every build choice its own "CHOICE (made after the data): " line,
followed by its own DELEGATED 2026-12-13 line, the whole sentence on one line. fr1b_job.py has 4, launch_fr1b_aws.py
27 and yield_gate.py 73. The docs lane counted them on 2026-12-21 at about 22:00Z and found exactly one DELEGATED
line after each CHOICE, before the next, and none elsewhere. A test in each lane's file checks the same. No test file
has an unindented line that starts with DELEGATED. Until fix round 4, fr1b_job.py had its 4 under one DELEGATED line
and the launcher had 15 under one, though this section said each had its own (the third review's misstated item). Fix
round 4 made that true. In fix round 5 the launcher split one bundled choice into three, and the gate split its
bundled paragraphs into one choice each. In fix round 6 the launcher added 3 and the gate added 10. In fix round 7
the gate added 2, and the launcher reworded 1. In fix round 8 the gate added 1, for the widened failed-upload rule,
and the launcher reworded 1, its CHOICE on the note's steps. In fix round 9 the launcher reworded the last sentence
of its lock-hold CHOICE, and the gate reworded the lead-in above its choices. Neither added or dropped one. In fix
round 10 the gate added 4: decisions (e) and (f), and two build choices of (e)'s, how the abort line is found and
that its reason is that one line. It also reworded its (c) CHOICE, its absent-check CHOICE and its row-naming CHOICE,
and its lead-in now names (c), (e) and (f). The launcher added none. Fix round 11 changed neither code file. In fix
round 12 the gate added 2: decision (h), and the order that has the record and commit checks refuse before the
failed-upload check. It reworded its absent-check, (c), X3 and row-naming CHOICEs, and its lead-in now names (c),
(e), (f) and (h). The launcher added none again. Fix round 13 changed neither code file. The gate's test now asserts
exactly 73, so this figure and that assert change together (GR6R-3).

**Job lane: fr1b_job.py, tests/conftest.py, tests/test_fr1b_job.py (53 tests).**
- fr1b_job.py imports FR-1's fr1_job.py unchanged and re-exports every name FR-1's launcher reads from its job
  module: E1B_TEMPLATE_PATH, GATE_PATH, LOCK_PATH, RUN_ARGS, STAGES, TEMPLATE_PATH, UV, UV_VERSION, UV_WHEEL_SHA256,
  bake, header, run_id, strip_fr1 and validate_run. It also gives ARMS, TASKS, STAGE_SEEDS, USED_SEEDS and
  CONDITIONS with the contract's values. Its import refuses an fr1_job that isn't FR-1's file in this checkout.
- run_id() gives fr1b_<arm>_<task>_s<seed>_<fr1_job.spike_tag(m, s, k)>. validate_run() takes both arms and refuses
  a seed outside its stage's block or in USED_SEEDS (B4).
- bake() reads fr1_job.py's working-tree bytes, CRLF read as LF, and compares them with that file's blob at the
  commit (B1, B2). It also refuses unless the blob's SHA-256 is FR-1's bound 1b9fe833... and the UV in memory is the
  blob's. bake() reads none of fr1b_job.py's own bytes (B3). The launcher refuses unless fr1b_job.py equals its blob
  at --commit and is at its section 9 value there. The gate checks that value too (below).
- tests/test_fr1b_job.py covers B1 to B4, the contract names and signatures, the seed blocks, the run-id tags, every
  row of plan.json and of the draft plan, the CLI, an ASCII and no-ids check on its own files, and the import guard's
  two refusals (an fr1_job from another file, or from another checkout). The job lane made no change in fix rounds 5
  and 6.

**Launcher lane: launch_fr1b_aws.py and tests/test_fr1b_launcher.py (S1 to S13 with S8a, G1 to G4; 141 tests).**
- A copy of FR-1's launcher with FR-1b's stages, runs/fr1b/ and the S3 prefix e1/fr1b. STAGE_ONCE is empty. PLAN_H is
  1.51 h, WAVE_MAX 18, the window 24 h, one run per instance. The bucket and its account are parsed from FR-1's
  launcher, so this file doesn't repeat the account id.
- Its docstring holds the submit rule and stage closure word for word. A test checks plan.json's "_submit_rule"
  against it. runs/fr1b/submits.json is a hash chain of submit and close entries.
- stage_closed(stage) gives (closed, why) from submits.json, launches.json, instance_hours.json and the status copies
  --collect writes. It makes no AWS call and runs no git. It returns not closed while runs/fr1b/launch.lock exists.
- Supply and extension submits need the yield verdict (SUPPLY, with c*) and launch only c*'s rows. They also need
  cells_yield.json and final hours on every yield instance. The extension also needs cells_supply.json. Each file's
  SHA-256 goes in the submit entry and every launch record.
- The lock. Before each RunInstances call, submit() writes the batch's IN FLIGHT note into runs/fr1b/launch.lock and
  flushes it to disk (write_lock()). The note holds the run ids, every ClientToken the batch may use, the read-only
  describe-instances, S3 and CloudTrail lines, the launch records to add and six numbered steps. Once the records
  are written, or every subnet answered a capacity code, the lock goes back to its pid line. launches.json reaches
  the disk first: _write_json_synced() flushes it with os.fsync before os.replace puts it in place. Since fix round 6
  submit() and close_stage() write submits.json the same way, so a submit entry is on disk before its first
  RunInstances. On an exception or Ctrl+C, hold_lock() appends a second note with why. If the records were already
  written, the handler puts the lock back to its pid line instead. main() deletes the lock only when no note was
  appended and the file holds no more than its pid line (lock_is_bare()). An empty lock means nothing was in flight,
  like a pid-only one. A note that can't be built or written stops the --submit before RunInstances. Since fix round
  7, when the second note itself can't be built, the short note appended in its place points to the note written
  ahead and says to delete the lock only as its steps say. It no longer gives a Name-tag lookup.
- The note's six steps. (1) Read launches.json first, and add nothing when it holds a record for every run id the
  note names. (2) Otherwise run describe-instances. (3) Add a listed instance's record. (4) If none is listed, look
  again no sooner than the note's time plus GONE_GRACE_H (1 h). (5) If EC2 still lists none, run the printed `aws s3
  ls` of each run id's prefix and the printed CloudTrail lookup of RunInstances per region. In S3 only status.json,
  boot.log, job.log or result.json shows a start, since the launcher itself puts job.py and job.py.lock there. The
  CloudTrail lookup starts TRAIL_SLACK_H (1 h) before the note's time, for clock error, and its --query keeps the
  events that hold the batch's ClientTokens. An event with no errorCode fills the record. A start that only S3 shows
  keeps the lock for the author. Only when EC2, S3 and CloudTrail all find nothing did none start. (6) Delete the lock
  once step 3 added the record(s), or every lookup found nothing. Step 1 deletes it at once when launches.json
  already holds every record. Section 6 step 10a follows these steps, and they match GATES.md section 4.7 (section
  8). Since fix round 8 the docstring's CHOICE on these steps says when the lock goes in GATES.md section 4.7's own
  sentences: once launches.json holds a record for every run id the note names, or once EC2, S3 and CloudTrail all
  find nothing, and in no other case. Its old ending, "only then is the lock deleted", is gone (the main session's
  decision (b) of 2026-12-18).
- Live and fresh checks. Before it spends, a --submit lists the live instances tagged with any FR-1b stage in both
  regions and refuses one with no launch record (live_instances(), unrecorded_problems()). A later --submit also
  reads each earlier instance of its stage fresh from EC2 and refuses while one isn't ended (fresh_state_problems()).
- Frozen files. Before any AWS call, and in the dry run, guards() applies the gate's section 9 check to the blobs at
  --commit (frozen_problems()). PRESPEC.sha256 must bind PRESPEC.md, every section 9 row must be filled, and each of
  the twelve files must be at its row. Only yield_gate.py may instead be named by one GATE_SHA256 line of
  DEVIATIONS.md, dated from the freeze day to today. The parsers are stdlib copies of the gate's, and a test holds
  them equal on edge cases and on the real PRESPEC.md and DEVIATIONS.md. Since fix round 8 the launcher's
  gate_rows_of() splits DEVIATIONS.md as the gate's deviation_lines() does, at LF only with CRLF read as LF, so a
  form feed, NEL, U+2028 or the like stays inside its line in both (the main session's decision (a) of 2026-12-18).
  It doesn't import the gate to do so. The parity test now reads the real DEVIATIONS.md as bytes.
- Launch commits. Once a run has launched, guards() compares, by blob bytes, every file it compares, plus each
  earlier launch commit's import closure, between --commit and the git_commit of every earlier launch record of any
  stage (launch_commit_problems()). Any difference refuses, and so does a record without a 40-hex git_commit.
  yield_gate.py is exempt only while a GATE_SHA256 line names it at --commit.
- The NotFound grace. settle_info() reads an EC2 "gone" as "unknown" until GONE_GRACE_H (1 h) after the instance's
  submitted_utc. record_hours() and status_rows() both read state through it. So a NotFound read right after launch
  makes no final hours, and --status shows it as unknown, not LOST.
- --collect lists the stage's S3 prefix once. It refuses when the listing lacks a status.json that --status just
  read. A run whose listed file failed to download gets nothing copied, and --collect refuses and writes no manifest.
  Each status copy records "s3_result_json" and "s3_job_log". It writes a status copy only once a run has a final rc,
  so a lost run whose hours aren't final gets none yet. MANIFEST.sha256 lists result files as <run_id>.json, job.logs
  as logs/<run_id>.log and status copies as status/<run_id>.json, and never boot.log. --collect leaves, and refuses
  on, any listed file whose bytes on S3 differ from its manifest line.
- Its build choices include rc "lost" for a lost run (PRESPEC CHOICE 18 matches it), --spot refused with --submit,
  no closure while runs/fr1b/launch.lock exists, the cells_yield.json check before supply or extension, and a stage
  that can take no more submits once its budget guard fails.
- The tests added in fix round 5 cover: a second Ctrl+C inside the handler, which still leaves the note; a Ctrl+C
  after the records, where the lock goes back to its pid line and is deleted; both pid-line writes failing, where
  the note stays; the order of the os.fsync and os.replace calls; the note's launches.json-first step and the
  empty-lock message; a second yield --submit whose window ends during its checks, refused by submit()'s own recheck;
  one refusal per frozen-file problem; the parser parity test; changed launcher bytes after a launch, refused before
  any AWS call; and the tree --collect wrote in the GR-14 test, scored by yield_gate.score_rows. The launcher lane
  ran 7 mutants, and the tests caught each one.
- The tests added in fix round 6 cover: both notes in the lock, each with its EC2, S3 and CloudTrail commands, every
  "none started" after the last lookup line and the --query checked with jmespath on fake events (test_ls1);
  stage_closed()'s second lock check (test_ls2); an extension --submit refused against a supply-stage launch commit
  (test_ls3); the per-batch ceiling stop inside submit(), ported from FR-1 (test_ls4); and submits.json fsynced and
  renamed at both write sites (test_ls5). test_r4_l2 and test_r4_l3 were updated for the synced submits.json and the
  six steps. The launcher lane ran 10 in-memory mutants, and the tests caught each one.
- The tests added in fix round 7 cover: a launches.json write and its re-read both failing after RunInstances
  answered, where the lock and its note naming the instance are kept, stage_closed() reads it as held and a rerun is
  refused (test_ls6_1); stage_closed()'s first lock check, a `yield --submit` with no --commit, a submit record
  pointing at the wrong stage or run id, and --max-runs (test_ls6_2a to test_ls6_2d); and the fallback note's new
  text, with no Name-tag lookup. test_gr14's X6 block now runs the gate's failed-upload check on the tree --collect
  wrote and finds the two failed uploads it holds. The final-rc CHOICE now lists "not-run". The launcher lane ran 6
  in-memory mutants, one of them also split in two, and the tests caught each one.
- The tests changed in fix round 8. test_r4_l5's parity test gains nine break characters that str.splitlines()
  splits at and git doesn't: form feed, U+2028, NEL, a lone CR, VT, \x1c, \x1d, \x1e and U+2029. Before a row, each
  must leave no row. Inside a row's reason, each must stay in the line. Every case, and three invalid UTF-8 cases, is
  also checked against the gate's parser. One new test pins GATES.md section 4.7's three sentences on when the lock
  goes in both the launcher's CHOICE and GATES.md, checks that "only then" is gone, and checks the note's steps 1
  and 6. The launcher lane ran 4 in-memory mutants, and the tests caught each one.
- The tests changed in fix round 9 (LS7-1 and the main session's decision (b)). The parity test now also puts each of
  the nine break characters as a row's last character, before its LF, where the row must come back with the break
  stripped. It also puts a bad byte, a BOM or a cut UTF-8 sequence before a row, where no row may come back. Each
  case is checked against the gate's parser too. The test for decision (b) checked the CHOICE's sentences on when the
  lock goes or stays against GATES.md section 4.7's three. It found those sentences with a word filter that missed
  "kept", "clear", "goes" and "released", so it didn't pin every one (LS8-2; fix rounds 10 and 11 closed most of
  that, as their bullets below say). It checked the reworded hold sentence, and it refuses "only then is the lock
  deleted" and "only then deletes" anywhere in the docstring. The launcher lane ran 18 parser and 8 docstring
  mutants, plus one unmutated control row for each set. The tests caught all 8 docstring mutants and 16 parser
  mutants. The two left are equivalent: one drops the CRLF step that rstrip() covers anyway, and one uses match where
  fullmatch can't differ. The eighth review later found parser mutants these tests missed (LS8-1, closed in fix
  round 10). The count stayed 140.
- The tests changed in fix round 10 (LS8-1, LS8-2 and decision (e)). The parity test in test_r4_l5 gains three cases,
  each with its own expected value and checked against the gate's parser. A NUL byte before a row gives no row. A row
  at the end of the file with no LF comes back. A bad byte inside a row's reason comes back as U+FFFD. The test for
  decision (b) now pins the note-steps CHOICE's last part, from "The lock is deleted once" to its DELEGATED line,
  with blanks normalized. It checked the CHOICE's earlier sentences with its word filter only, so a changed earlier
  sentence could get past it (the ninth review's LT7-3, its mutant H8, which fix round 11 closed). It asserts that
  CHOICE holds "Only when EC2, S3 and CloudTrail all find nothing did none start." Its word filter also finds kept,
  clear, goes, gone, releas, remain and held. It pins the S3-only CHOICE's "the note says to keep the lock and take
  it to the author" and the hold CHOICE's last sentence exactly. One new test reads the user data, both L.USER_DATA
  and a rendered two-run yield user data. The job's stdout and stderr go to job.log, and PYTHONUNBUFFERED=1 is
  exported before the job starts. finish() puts job.log, status.json and boot.log, never result.json. The one
  result.json put is the end-of-run path's, and the job.log put is on the next line. The launcher lane ran 4 parser
  mutants (P1, P2, P3 and P16), 9 docstring mutants (D1 to D9) and 8 user-data mutants (U1 to U8), plus one unmutated
  control. The tests caught all 21, and the control passed. launch_fr1b_aws.py didn't change. The count is now 141.
- The tests changed in fix round 11 (LT7-1 and LT7-2, from the ninth review). The parity test in test_r4_l5 now
  asserts that the launcher's GATE_ROW and the gate's DEVIATION_ROW have the same flags, re.UNICODE. It gains ten
  rows whose reason starts with a blank: the nine break characters and a no-break space. Each must give no row, and
  each is checked against the gate's parser. The test for decision (b) now pins three CHOICEs whole, each from its
  CHOICE line to its DELEGATED line with blanks normalized: the hold CHOICE, the note-steps CHOICE from its start,
  and the S3-only CHOICE. It then runs a wider word filter over every other sentence of the docstring. The filter has
  19 stems, among them lock, kept, clear, goes, drop and lift. The sentences it finds must equal a list of 27 written
  into the test. One gap is left, and both test docstrings name it: a sentence outside the three CHOICEs that uses
  none of the filter's words isn't caught. Once frozen, the launcher's text is bound by its PRESPEC section 9
  SHA-256. The launcher lane ran 36 in-memory mutants, plus an unmutated control and a rebuild of the real parser
  (P0), which both passed. The tests caught 35. The one left, H10, adds "After a day the file may be thrown away."
  outside the three CHOICEs, which is the named gap. launch_fr1b_aws.py didn't change, and the count stays 141.
- The tests changed in fix round 12 (LTR10-1 to LTR10-3, from the tenth review). The passing case of the GATE_SHA256
  test now dates its line on the rig's freeze day, 2026-12-14, then 2026-12-19, then the rig's today, 2026-12-20, in
  a loop, so the count stays 141. The user-data test now pins every line that matches an upload filter (s3, aws, put,
  boto, curl, wget, rclone or $B), 15 lines, and every result or $RES line, 4 lines, on the template and on a
  rendered user data. Those cover the end-of-run put `[ -f "$RES" ] && put "$RES" "$B/result.json"`, a plain exists
  test that decision (h) rests on. They cover the `rm -rf "$W/run" "$RES"` before each run's job too. The word filter
  of the (b) test now also runs over every function docstring, and the 48 sentences it finds are pinned to a second
  list. The module docstring's pin (LT7-2) stands. test_gr14's X6 part now expects decision (h)'s refusals. Its fake
  --collect tree holds placeholder result files that aren't JSON, so each run with a result file in S3 now refuses as
  unreadable. The launcher lane ran 55 in-memory mutants and 3 controls. The controls passed, and the tests caught
  54. H10 is left, the named gap, as before. launch_fr1b_aws.py didn't change. (Fix round 13 widened both
  filters and added a whole-text pin of the user data. See the next bullet.)
- The test changed in fix round 13 (LTR11-1, from the eleventh review). The user-data test now also compares
  L.USER_DATA in memory with FR-1's whole user-data text, the USER_DATA string in FR-1's launcher file. Its $B and
  $RES filters now take each name with or without braces. Without these, the review's mutant U18 passed. It adds
  `rm -f "${RES}"` between the poll loop and the wait. The 15 and 4 line counts don't change. The launcher lane ran
  83 in-memory mutant runs: 77 real mutants and 6 controls or rebuilds. The tests caught 76, and the controls passed.
  H10 is left, the named gap. launch_fr1b_aws.py didn't change, and the count stays 141.

**Gate lane: yield_gate.py and tests/test_fr1b_yield_gate.py (Y1 to Y4; 322 tests).**
- A copy of FR-1's screen_gate.py with conditions in place of rungs. Its class, health, cell, per-condition and
  decision rules in its docstring match GATES.md sections 4.1 to 4.6.
- It writes runs/fr1b/yield_verdict.json, and with `--census` runs/fr1b/cells_<stage>.json, each with mode "x".
- It imports launch_fr1b_aws inside a function and refuses unless stage_closed() returns closed.
- The bound checks come first, before stage_closed() runs and before any result file is read. PRESPEC.md must be at
  the LF SHA-256 PRESPEC.sha256 binds. Each of section 9's twelve files must be at its value: GATES.md, the plan file
  it reads, launch_fr1b_aws.py, fr1b_job.py and itself; FR-1's fr1_job.py, screen_read.py and sealed_step.py; and
  e1_event.py, sustained_drop_v2.py, e1b_offline_gate.py and twin_gate.py. A row still at "fill at freeze" refuses.
  Only the gate itself may instead be named by a GATE_SHA256 line of DEVIATIONS.md. fr1b_job and launch_fr1b_aws
  must be imported from this folder, fr1_job, screen_read and sealed_step from FR-1's, and e1_event and
  e1b_offline_gate from experiments/.
- A GATE_SHA256 line in use must be dated from the freeze day, the UTC date on PRESPEC.sha256's line, to today UTC.
  So that line must give its time as YYYY-MM-DDTHH:MM:SSZ. DEVIATIONS.md must equal its blob at HEAD, and since fix
  round 6 so must the gate itself. It makes both HEAD checks only once every other bound file passes.
- Since fix round 6 it refuses a failed upload, after stage_closed(): a launched run whose status copy says
  "s3_job_log": "absent" with an integer or "stalled" rc, or "s3_result_json": "absent" with rc 0. A dated
  ACCEPT_ABSENT row of DEVIATIONS.md for that run lifts it. The run is then classed as before, and the verdict and
  the census list the row under "accepted_absent". A malformed row, a row with no such run, two rows for one run, a
  row dated outside the freeze day to today, and an uncommitted DEVIATIONS.md all refuse. The census refuses rows for
  yield runs that differ from the verdict's, or the same rows in another order (GATES.md sections 4.1 and 4.9). Since
  fix round 8 it also refuses "s3_job_log": "absent" with rc "interrupted" and an integer step, which the user data
  can reach only by a failed job.log put in finish() (the main session's decision (c) of 2026-12-18). A bool step
  doesn't count as an integer, as in the user data's set_status. An "interrupted" rc with no integer step isn't a
  job.log case. Since fix round 10 it also refuses "s3_result_json": "absent" at any rc while the run's job.log has a
  line that starts "FR1 ABORT during training, partial result written: " whose rest screen_read.abort_of labels
  lr-check-setup or lr-check (decision (e)). It reads job.log for that only while the status copy records
  "s3_result_json": "absent", and it keeps only the label, never the text (abort_labels()). It also refuses rc "lost"
  with "s3_result_json": "present" and "s3_job_log": "absent" (decision (f)). absent_cases() holds the case list, and
  upload_cases() gives it a run's status copy and abort labels. The verdict and the census both reach every run
  through upload_cases(), so they ask for rows for the same runs. Each widening has its own CHOICE line. The refusal
  message now says such a run "could change the verdict or the census unseen", since a lost build failure isn't
  SUPPLY into STOP. No doc quotes it. Since fix round 12 it also refuses "s3_result_json": "present" at any rc while
  screen_read.load reads the collected result file as unreadable (decision (h)). For that it opens each result file
  whose status copy records "present" through load alone, and keeps only whether load read it (result_unreadable()).
  The order changed with it. The record and commit checks, and the census's stamp check, refuse first, with no result
  file opened. The failed-upload check comes next, before any result value is used for a class, and score_rows comes
  last. Each change has its own CHOICE line.
- Since fix round 7 it splits DEVIATIONS.md into lines at LF only, CRLF read as LF (deviation_lines()), for both kinds
  of row. A form feed, NEL, U+2028 or the like stays inside its line, so row-shaped text after one isn't a row. Its
  printout writes each row with non-ASCII characters as backslash escapes. Each is a new CHOICE line.
- At the git_commit of every covered launch record, once per commit, every file launch_fr1b_aws.guards() compared at
  --commit must equal its blob there (launch_files()). Only the gate's own comparison is skipped, and only while a
  GATE_SHA256 line is in use. The verdict and the census then record the line under "gate_deviation" (GATES.md
  section 4.9).
- It refuses a launched run with no job.log on disk unless its status copy says "s3_job_log": "absent", and it
  checks the manifest's job.log and status-copy lines as it checks result files (GATES.md section 3).
- inputs_sha256 holds launches.json, instance_hours.json, instance_hours_source.json and submits.json among the
  rest. Later launcher commands change all four, so each verdict and census gets a snapshot of them (section 6 step
  15). launches.json also stays local (steps 5 and 16). The plan read, PRESPEC.sha256, fr1b_job.py, the gate and,
  while a line is in use, DEVIATIONS.md go in by their LF SHA-256, so a CRLF checkout records section 9's value.
- A lost run's rc "lost" isn't 0, so (c1) fails and a scored lost run is excluded. One with no STEP at or above 101
  is not run.
- The tests added in fix round 5 cover: each newly bound file at 64 zeros and at "fill at freeze", refused with
  stage_closed() never called; the fourth review's probe; a --plan file at another path, refused, and a CRLF copy of
  plan.json, accepted; the launcher's import origin; a line dated before the freeze day or after today, refused, and
  one dated on either end, accepted; a PRESPEC.sha256 line with no usable time; DEVIATIONS.md not committed, or off
  its HEAD blob; the LF hashes in inputs_sha256; and four refusals while a line is in use. The gate lane ran 8
  mutants, and the tests caught each one.
- The tests added in fix round 6 cover: each failed-upload case refused without a row and recorded with one; the
  rc 0 result and job.log cases through SUPPLY and STOP; a supply run's row; the rows the gate can't use; the HEAD
  check; the rcs that need no row, with a lost run at STEP 399 scored, failing (c1) and counted in S_c; both keys at
  once; the case table; rows recorded as written and in the file's order; and the real DEVIATIONS.md, which holds no
  line that fails as a row. test_gr5_1 checks 25 bound-file refusals while a GATE_SHA256 line is in use, and
  test_gr5_2 the gate's own HEAD check. The gate lane ran 61 in-memory mutants, and the tests caught each one.
- The tests added in fix round 7 (55) show that a DEVIATIONS.md row in use routes only what it names. Under an
  ACCEPT_ABSENT row, and under a GATE_SHA256 row, the verdict and the census still refuse each other problem: an
  unplanned launch record, a file off its blob at the launch commit, an E1b identity problem, GATES.md off its row, a
  stage not closed, another run's failed upload, a status copy off MANIFEST.sha256, and hours not final. The census
  also refuses an edited verdict (a run's cell or the decision), a reworded row, and a supply census whose stamps
  don't match. Checks made before scoring use no result value. Since fix round 12 only the failed-upload check opens
  a result file before scoring, through load alone. Others cover the census's order check on "accepted_absent", and
  lines split at LF only over 9 line-break characters, end to end. The gate lane ran 31 in-memory mutants. 29 were
  caught. The other 2 can't change a result: one drops the CRLF step that rstrip() covers anyway, and one ignores the
  stage in a check that an earlier check already makes.
- The tests added in fix round 8 (3). A new test gives I1 3/9 LD twins at 1.85 h plus one twin interrupted at
  STEP 250 after 0.5 h. With that twin's job.log in S3, it's scored, (d) holds and the decision is SUPPLY at I1. With
  the put failed and no row, the verdict and the census refuse before any result value is used for a class. With the
  row, the verdict is STOP and both record the row. "log rc interrupted" joins the parametrized failed-upload test,
  and the supply-run test now runs over "stalled" and "interrupted". The case table has 24 new rows. Three older
  tests whose "interrupted" run carried a step now give it a null step, so they still test a reading that needs no
  row. The gate lane ran 7 in-memory mutants, and the tests caught each one.
- The tests changed in fix round 9 (GR6R-3 and DS7-3). test_build_choices_carry_their_labels now asserts exactly 67
  CHOICE lines, the figure this section gives, so a dropped CHOICE and DELEGATED pair fails. It also asserts that the
  2026-12-18 widening's CHOICE line appears once, and it pins the docstring's lead-in, which now says that "the main
  session's" marks its decisions of 2026-12-13 and its widening of 2026-12-18. The refusal message for a failed
  upload now ends "(the main session's decision of 2026-12-13, widened on 2026-12-18)". No test or doc quotes the old
  words. The gate lane ran 5 in-memory mutants, and the tests caught each one. The count stays 251.
- The tests added in fix round 10 (16) cover decisions (e) and (f). For (e), a run has result.json absent and an
  abort line labelled lr-check or lr-check-setup in job.log, at rc 1, "stalled", 124, 137, "interrupted" and "lost",
  the last two at STEP 150 and with no step. Each refuses without a row, before any result value is used for a class.
  With the row each is classed as before and recorded under "accepted_absent" in the verdict and the census, and each
  refuses again once the row goes. A stakes test gives I1 4/9 and I2 3/9 LD twins with the aborted run's file
  collected, which is STOP AND ASK. With its put failed the gate refuses, and with a row the verdict is SUPPLY at I1.
  Other tests cover the readings that need no row, the label kept and never the text, a job.log read only while
  result.json is absent, lines split at LF, CR or CRLF, and the job template's order of the result write and the
  abort line. For (f), a stakes test like (c)'s gives SUPPLY with the lost run's job.log in S3, a refusal when that
  put failed, and STOP with a row. A table runs 179 readings of one run through upload_cases() on real files. Every
  reading of a started run with a file S3 lacks refuses, unless it's one of GATES.md section 4.1's cases left
  (UNCAUGHT). test_build_choices_carry_their_labels now asserts 71. The gate lane ran 22 in-memory mutants, 16 for
  (e) and 6 for (f), and one control. The tests caught all 22, and the control passed.
- The tests added in fix round 11 (4, from the ninth review's GR8-3). One new test runs over (e) and (f) and over the
  supply and extension census. I1 at 3/9 LD twins gives SUPPLY at I1. One supply run is launched, and for the
  extension census one extension run too. The run of the census's own stage gets (e)'s reading (rc 1, STEP 150, no
  result.json, an lr-check abort line in that stage's job.log) or (f)'s (rc "lost", result.json in S3, no job.log).
  Without a row the census refuses before any result value is used for a class. It names the run once, leaks no abort
  text and writes no file. With the row it's written, it records the row under "accepted_absent" with DEVIATIONS.md's
  LF SHA-256 in inputs_sha256, and the run is classed as before. With the row gone it refuses again. No earlier test
  ran an extension census. Two older tests gain runs and asserts for three mutants the ninth review found the tests
  missed: a job.log read whenever result.json isn't "present", labels read only when job.log is "present" too, and a
  reason stripped of its leading blanks. The gate lane ran 7 in-memory mutants and a control. The tests caught all 7,
  and the control passed. yield_gate.py didn't change. The count is now 271.
- The tests added in fix round 12 (51) cover decision (h), the new order and the tenth review's GR9-2 and GR9-3. For
  (h), a run whose result.json in S3 is cut short, empty, not an object or not UTF-8 refuses without a row at rc 1,
  "stalled", 124, 137, "interrupted" at STEP 150 and with no step, "lost" and 0, before any class is read (32 tests).
  With the row it's classed by its STEP lines, scored and excluded or not run, and recorded under "accepted_absent"
  in the verdict and the census. With the row gone the census refuses again. A unit test cuts a real json.dump output
  at every length and checks that load reads each cut as unreadable and that result_unreadable() keeps only the bit.
  Another runs the case table. A stakes test at rc 137, "stalled" and 1 gives STOP AND ASK by rule 1 with the whole
  partial file. Cut to a third, the file makes the gate refuse, and with a row the verdict is SUPPLY at I1. The
  supply and extension census test gains an (h) run (2 tests). The table of readings gains a result dimension:
  readable, each of the four unreadable kinds, and absent. That's 267 readings, 88 of them unreadable, and each
  unreadable one refuses. The cases left (UNCAUGHT) are the same 46 readings as before, since each has a readable
  result.json or none in S3. GR9-2 runs 8 break characters (U+000B, U+000C, U+001C to U+001E, U+0085, U+2028 and
  U+2029) and LF, CR and CRLF through abort_labels() (8 tests). GR9-3 opens a stage and checks that the verdict and
  the census refuse before abort_labels(), result_unreadable() or load runs (4 tests). The earlier failed-upload
  refusal tests now spy on the class step (no_class) in place of load, and the bullets above say so. The record,
  commit, bound, closed and stamp cases keep the spy on load, so they pin the new order.
  test_build_choices_carry_their_labels now asserts 73 and pins the new lead-in. The gate lane ran 12 in-memory
  mutants, and the tests caught each one. The count is now 322.
- The test changed in fix round 13 (GR10-3, from the eleventh review).
  test_e_job_log_is_read_only_while_s3_lacks_result_json now also pins when (h) reads a result file. One run's status
  copy records "absent" while a cut file sits on disk under its name. Another's copy has no "s3_result_json" key and
  a readable file on disk. While absent_upload_problems() runs, spies on result_unreadable() and load must each see
  only the one result file whose copy records "present". The gate lane ran 4 new in-memory mutants, among them the
  review's, which reads every file whatever its copy says. The tests caught each one. yield_gate.py didn't change,
  and the count stays 322.

The code lanes finished fix round 11 at 2026-12-19T02:42Z and 02:57Z, the end times of the launcher's and the gate's
last runs. Neither changed its code file then. In fix round 12 the gate lane changed yield_gate.py, last at
2026-12-19T04:51:41Z, and its test file, at 04:31Z. Its last run came after its last edit. The launcher lane changed
only its test file, at 04:42Z, and its last run ended at 04:54:12Z. In fix round 13 neither lane changed its code
file. The launcher lane changed its test file at 06:00:52Z, and its run of that file began at 06:02:15Z. The gate
lane changed its test file at 06:01:38Z, and its run of that file ended at 06:08:50Z. launch_fr1b_aws.py last
changed at 2026-12-18T21:53Z. PRESPEC section 9's five FR-1b rows are filled at freeze step 2, from the files as
they stand then. The main session decided the seventh and eighth reviews' calls on 2026-12-18 as (e) and (f), and
fix round 10 made both. It decided the ninth and tenth reviews' calls, DS9-1 and GR9-1, as (g) and (h). Decision (g)
changes no file, and fix round 12 made (h). No call waits, and no edit does. The eleventh review's GR10-2 asked for
one sentence of yield_gate.py's (h) CHOICE to match GATES.md section 4.1 on when the job ignores SIGTERM. The main
session made that edit on 2026-12-21 at 23:59Z (section 14's last part). It changed only the docstring and kept the
73 CHOICE and DELEGATED pairs.

## 8. Decisions and open items for the main session

### Decisions recorded

**Lost runs.** PRESPEC CHOICE 18 and the four lost-run sentences in PRESPEC section 8's residual-risk bullet change
when a stage closes under PRESPEC's closure rule, and how a lost run enters PRESPEC section 4. That's a substantive
change from PRESPEC_DRAFT.md, so the route was the main session's. It kept CHOICE 18, so PRESPEC needs no edit. The
revert route listed here before (drop CHOICE 18 and its sentences, LOST_RC and lost_status()) wasn't taken.
Changing the route after the freeze is a DEVIATIONS.md row.

Main session's route:

2026-12-13: the main session kept CHOICE 18. A lost instance is an infrastructure event, not an outcome, so its run counts as not run and its stage can close.
DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
2026-12-13, correction by the main session: per PRESPEC section 4, a lost run with a STEP at or above 101 is scored, fails (c1) on rc "lost", is excluded and counts in its condition's S_c. Only a lost run with no STEP at or above 101 counts as not run. The decision above (CHOICE 18 kept) stands; only its reason clause is corrected here.
DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

The docs lane's note, not a main-session line. The correction matches the frozen text. PRESPEC section 8 says
"Section 4 classes it like any other run", and GATES.md section 7 repeats it. Under section 4's class rule, which is
unchanged, a lost run whose job.log has no STEP at or above 101 is not run. One with a STEP at or above 101 is
scored, fails (c1) on rc "lost" and is excluded. It counts in its condition's S_c but never in Y_c, as an
"interrupted" or "stalled" run would under FR-1's rules. Since it counts in S_c, it can change a condition's state
and its Y_c / S_c share.

How common the scored case is follows from the user data in launch_fr1b_aws.py. While a run goes, the instance pushes
only status.json to S3. It puts job.log only after the job exits, or in finish() when the instance stops early. Both
times that comes before the final status.json. A run is lost when no final rc reached S3. So a lost run has a job.log
in S3 only if that put worked and then the final status.json put failed, or the instance went down between the two.
An instance that goes down hard mid-run never puts job.log. So for almost every lost run, --collect records
"s3_job_log": "absent", rule 3 reads no STEP line, and the run is not run. The scored case needs a job that had
already exited, or a finish() cut short after its job.log put. Such a run may have reached STEP 399 and is still
excluded by (c1). Until fix round 10 the failed-upload refusal (GATES.md section 4.1) didn't cover rc "lost". Fix
round 10 had it cover two lost-run readings, and fix round 12 a third. Under the main session's decision (f) below,
it covers result.json in S3 with no job.log. Under its decision (e), it covers job.log in S3 with an abort line
labelled lr-check-setup or lr-check and no result.json in S3. Under its decision (h), it covers a result.json in S3
that screen_read.load can't read, at rc "lost" as at any other. A lost run with neither file in S3 is one of GATES.md
section 4.1's cases left, which the gate can't tell from an instance that went down mid-run.

**Step 5, done.**

CHOICE (made after the data): 2026-12-13, the main session: runs/fr1b/launches.json, runs/fr1b/audit/,
runs/fr1b/launch.lock and runs/fr1b/inputs_*/launches.json went into .git/info/exclude, a local file git doesn't
commit, as FR-1 did for runs/fr1/launches.json.
DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

The docs lane read .git/info/exclude at about 10:45Z and again at about 12:55Z, and found those four lines. The
logs decision below added three more (section 6 step 5).

**Step 16, the collected result files and logs.**

CHOICE (made after the data): 2026-12-13, the main session: the collected result files,
runs/fr1b/<stage>/<run_id>.json, stay local and uncommitted, like runs/e1b raw data, until the C14b addendum pre-spec
is frozen. The committed census records their SHA-256.
DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

2026-12-13, the main session: collected job.log and boot.log copies and status copies stay local with the result files until an identity scan; step 16 commits no log. .git/info/exclude now holds runs/fr1b/*/fr1b_*.json, runs/fr1b/*/logs/ and runs/fr1b/*/status/ (checked with git check-ignore). MANIFEST.sha256 and the census are committed.
DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

Section 6 steps 5 and 16 now match. The docs lane read .git/info/exclude on 2026-12-18 and found the three lines,
and git check-ignore matched a sample of each kind (step 5). The old open item on boot.logs is moot for now:
MANIFEST.sha256 doesn't list them, but no boot.log is committed. If the logs are committed after the identity scan,
no recorded SHA-256 covers a boot.log. The gate reads no boot.log for any number, and listing them would be a
launcher change.

**"gate_deviation" and PRESPEC section 6.**

CHOICE (made after the data): PRESPEC section 6's census key list doesn't name "gate_deviation", and the docs lane
didn't add it. The key appears only while the gate runs under a GATE_SHA256 line of DEVIATIONS.md, which is itself a
recorded departure from the frozen text. GATES.md sections 4.8 and 4.9 say so. Since fix round 5, GATES.md section
4.9 and DEVIATIONS.md also say the departure includes the key, so GATES.md's top CHOICE (SPEC is the rule) doesn't
apply to it. Adding it to section 6 would be a 21st change from the draft. The main session kept it out (below).
DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

**No route after the freeze for any bound file but the gate.**

2026-12-13, the main session: GATES.md, plan.json, launch_fr1b_aws.py and fr1b_job.py get no route after the freeze. If one must change before any launch, the main session freezes a new PRESPEC version under a new commit pair and records it in DEVIATIONS.md. After any launch, the stage stops and the change goes to the author.
DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

No code changed for this. The gate and a --submit already refuse while one of the four is off its section 9 row.
GATES.md section 4.9 and DEVIATIONS.md's header now state the decision. The launcher comment that still gave a
changed launcher a DEVIATIONS.md line was cut in fix round 6.

**Failed uploads (X3).**

2026-12-13, the main session: the gate refuses when a launched run's status copy says "s3_job_log": "absent" while its rc is an integer or "stalled", or says "s3_result_json": "absent" while its rc is 0, unless DEVIATIONS.md has a dated row for that run in the form ACCEPT_ABSENT <run_id> <YYYY-MM-DD> <reason>. With the row, section 4 classes the run as now, and the verdict and census record the row under "accepted_absent". So a failed upload can't turn SUPPLY into STOP without the author seeing it.
DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

The gate lane built it in fix round 6 (section 7). GATES.md sections 3, 4.1, 4.8 and 4.9 and DEVIATIONS.md's header
state it, with the row form beside the GATE_SHA256 form. It's a refusal, not a new decision rule: PRESPEC section 5's
rules 1 to 5 don't change, and PRESPEC.md is unchanged. A failed result.json upload at rc 0 is covered too. A failed
final status.json upload isn't, since that run gets rc "lost" (the lost-run note above). Since fix round 7, GATES.md
section 4.1 gives the refusal its own CHOICE line with its own DELEGATED line, as section 3 does for the job.log
check. DEVIATIONS.md also has a CHOICE line with its own DELEGATED line: an ACCEPT_ABSENT line gets no table row,
since the run is still classed as PRESPEC section 4 says. Since fix round 10 the refusal also covers the readings of
decisions (e) and (f) below, and since fix round 12 decision (h)'s. GATES.md section 4.1 names the cases left.

2026-12-18, the main session, a correction to the failed-upload line above: its last sentence is wider than the rule. A failed upload can still turn SUPPLY into STOP without the author seeing it in the cases GATES.md section 4.1 names as left, among them a run whose final status.json didn't reach S3 either. Decisions (c), (e) and (f) below narrow those cases, and GATES.md section 4.1 is the rule.
DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

**The late lock (DC4-2, LS-1).**

2026-12-13, the main session: a lock with a note is cleared only after the EC2, S3 and CloudTrail lookups all find nothing, as GATES.md 4.7 says; the launcher's note now prints all three.
DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

The launcher lane built the note's six steps in fix round 6 (section 7), and section 6 step 10a follows them. GATES.md
section 4.7 now names the S3 files that count and says a start only S3 shows leaves the lock for the author.

Read alone, the decision's words and GATES.md section 4.7 as it stood in fix round 6 cleared the lock only when the
three lookups find nothing. That left out a lock whose record is already in launches.json, or was just added from an
EC2 or CloudTrail answer. Such a lock would then never go, and every --submit, --close-stage and stage_closed() would
refuse for good. The note's steps 1 and 6 delete it in both cases. Since fix round 7, GATES.md section 4.7 names both
cases beside the all-find-nothing one, as the note does, and section 6 step 10a's last bullet matches. This restates
the launcher's mechanics. It isn't a new call. Fix round 8 gave the launcher's docstring CHOICE the same words, under
the main session's decision (b) below.

2026-12-18, the main session, a correction to the late-lock line above: a lock with a note is also cleared once its records are in launches.json, whether they were there already or were just added from an EC2 or CloudTrail answer (the note's steps 1 and 6, GATES.md section 4.7). The words above name only the case where all three lookups find nothing.
DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

**Kept as they stand.**

2026-12-13, the main session: kept as they stand: the lock's file-sync note, the root-login wording, PRESPEC section 12 changes 17 to 19, and gate_deviation outside PRESPEC section 6.
DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

What those four were:
- The lock and a file-sync client. write_lock() rewrites runs/fr1b/launch.lock in place twice per batch. If a sync
  client blocks the write before RunInstances, the --submit stops before it spends. If it blocks the reset after the
  records are written, the --submit stops and main() deletes the lock. Both are safe, but each costs a rerun.
- The root login. The caller_root words pass the launcher's --allow-root check for every stage, since that check is
  FR-1's and isn't scoped to a stage. So each later question must name the root login itself. GATES.md section 8,
  approvals.json and plan.json say so.
- PRESPEC section 12's changes 17 to 19 go beyond the two 12-13 facts the brief named. They fix a status line that
  the rerun made false, and they carry their own CHOICE and DELEGATED lines in section 12.
- "gate_deviation" stays out of PRESPEC section 6 (the CHOICE above). "accepted_absent" stays out too, under the
  failed-upload decision.

**The four items left open after fix round 7 (decided 2026-12-18).** Each one changes a bound file or keeps it as it is,
so all four were settled before freeze step 2. The lanes make what's taken in the next fix round, and the docs lane
then refreshes sections 1, 2, 6 step 2, 7 and 14.

2026-12-18, the main session: (a) the launcher's DEVIATIONS.md line split is taken. gate_rows_of() in launch_fr1b_aws.py splits DEVIATIONS.md the way yield_gate.deviation_lines() does (at LF only), so the launcher and the gate read the same lines, as GATES.md section 4.9 says. test_r4_l5's parity test gains a form-feed case and a U+2028 case.
DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

2026-12-18, the main session: (b) the launcher's lock CHOICE wording (DC6-1) is taken. Its docstring CHOICE on the note's steps names the record cases, as GATES.md section 4.7 and the note's steps 1 and 6 do: the lock goes once its records are in launches.json (already there, or just added from an EC2 or CloudTrail answer), or when EC2, S3 and CloudTrail all find nothing.
DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

2026-12-18, the main session: (c) a failed job.log put at rc "interrupted" (XL6-1) is taken. This widens the 2026-12-13 failed-upload decision: the gate also refuses a launched run whose status copy says "s3_job_log": "absent" while its rc is "interrupted" with an integer step, unless DEVIATIONS.md has an ACCEPT_ABSENT row for that run. absent_cases(), its tests, GATES.md section 4.1 and DEVIATIONS.md's header change with it, and GATES.md section 4.1 also says that finish() puts job.log on an interrupted run. With this, the sentence that a failed job.log or result.json upload can't turn SUPPLY into STOP without the author seeing it holds for that case too.
DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

2026-12-18, the main session: (d) a check for an ended instance with no launch record is declined. No ended-instance check is added to launch_fr1b_aws.py. EC2 lists a terminated instance only for a short time after it ends, so a describe-instances check can't close the gap it's meant to close, while CloudTrail's RunInstances events can. Section 6 step 10a's EC2, S3 and CloudTrail lookups stay the guard, and a lock with a note is never deleted without them.
DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

2026-12-18, the main session, a correction to (d)'s last clause: a lock whose records are all in launches.json already is deleted with no lookup (the note's step 1), as the late-lock correction above says. The EC2, S3 and CloudTrail lookups guard every other lock with a note.
DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

**Calls the seventh and eighth reviews raised (decided 2026-12-18).** Each changes a bound file, so both were settled before freeze step 2.
The lanes make them in the next fix round, and the docs lane then refreshes sections 1, 2, 6 step 2, 7 and 14.

2026-12-18, the main session: (e) GR6R-1, with GR7-1's stalled, timeout and interrupted variants, is taken in the gate, not in the user data. yield_gate.py also refuses a launched run whose status copy says "s3_result_json": "absent" while its collected job.log has a line that starts "FR1 ABORT during training, partial result written: " whose reason screen_read.abort_of labels lr-check-setup or lr-check, at any rc, unless DEVIATIONS.md has an ACCEPT_ABSENT row for that run. fr1_job.py prints that line to stderr, which the user data sends to job.log, right after it writes result.json and before it exits, so the line is there whether the run then exits 1, stalls, times out or is interrupted, as long as job.log reached S3. From that line the gate keeps only abort_of's label, never the text. With the row the run is classed as now. launch_fr1b_aws.py doesn't change. The gate's code and tests, its docstring on what it reads from job.log, GATES.md sections 3 and 4.1 and DEVIATIONS.md's header change with it, and GATES.md section 4.1 names the cases still left.
DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

2026-12-18, the main session: (f) DS8-1's lost-run widening is taken. The gate also refuses a launched run whose status copy says rc "lost" with "s3_result_json": "present" and "s3_job_log": "absent", unless DEVIATIONS.md has an ACCEPT_ABSENT row for that run. In the user data only the end-of-run path puts result.json, and it puts job.log right after, so that reading means the job.log put failed or the instance stopped between the two puts. absent_cases(), its tests, GATES.md section 4.1 and DEVIATIONS.md's header change with it, and GATES.md section 4.1's reason clause for lost runs is narrowed to the case where result.json didn't reach S3 either.
DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

**Calls the ninth and tenth reviews raised (decided 2026-12-18).** Both came after fix round 7's lines above. The
lanes make them in fix round 8, before freeze step 2.

2026-12-18, the main session: (g) DS9-1. Decision (e)'s job.log read stays outside PRESPEC, as fix round 11 left it,
and no file changes for this call. The read only adds a refusal. The label it keeps never feeds a class, a verdict or a
census number, and with an ACCEPT_ABSENT row the run is classed exactly as PRESPEC section 3's imported rule classes
it. GATES.md states the read in sections 3, 4.1 and 4.9 and as the top CHOICE's third exception, and PRESPEC section 9
binds GATES.md and yield_gate.py by hash, so the read is fixed at freeze, as "gate_deviation" and "accepted_absent"
are. The imported FR-1 sentence still governs what job.log gives the classification: the largest STEP index.
DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

2026-12-18, the main session: (h) GR9-1 is taken in the gate, failing closed. yield_gate.py also refuses a launched
run whose status copy says "s3_result_json": "present" while the collected result.json is one screen_read.load
reads as unreadable, at any rc, unless DEVIATIONS.md has an ACCEPT_ABSENT row for that run. After an abort,
fr1_job.py ignores SIGTERM and writes the partial result with open and json.dump. A KILL inside the dump (rc 137, or
timeout's kill 120 s after the watchdog's TERM, rc "stalled") or a failed write (a full disk, which exits 1 before
the ABORT line prints) leaves a truncated or empty result.json, and the end-of-run put uploads it. Read as now, such a
run is classed by its STEP lines, so a build failure and rule 1's STOP AND ASK could be lost unseen. With the row the
run is classed as now and recorded under accepted_absent. If the gate already refuses some of these readings (rc 0,
say), it keeps that refusal and this one covers the rest. launch_fr1b_aws.py doesn't change. The gate's code, tests
and docstring change with it. So do GATES.md section 4.1, which names this reading and narrows case 3 to a kill or
crash before the job opens result.json, with a crash between the abort and the print added to case 3's causes, and
DEVIATIONS.md's header.
DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

2026-12-22, the main session: a correction to the (h) line above, on three points. The docs lane passed up the first
two. First, case 3 isn't only a kill or crash before the job opens result.json. One during or after the write gives
the same reading if the result.json put then fails too (GR10-1). GATES.md section 4.1 says so, and it's the rule.
Second, "(rc 0, say)" reads as if the gate already refused an unreadable result.json for that alone. Before (h) it
refused none for that alone, at any rc. It refused such a run only when another reading held too, such as an absent
job.log. Third, "After an abort, fr1_job.py ignores SIGTERM" is loose: the job ignores SIGTERM after a first one, and
from the line after its training block, as GATES.md section 4.1 says. No point changes what was built.
DELEGATED 2026-12-22: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

### Open items

None since 2026-12-18. The four items fix round 7 left here, and the calls the seventh and eighth reviews raised (GR6R-1 with GR7-1, and DS8-1), are decided above.

2026-12-18 (later), the main session: two calls came after the line above, DS9-1 and GR9-1. Both are decided above
as (g) and (h). Nothing else waits on the main session.

The docs lane's note, not a main-session line. The ninth review raised DS9-1 and the tenth raised GR9-1 after the
lines above. The main session decided DS9-1 as (g) and GR9-1 as (h), both above. Under (g), decision (e)'s job.log
label read stays outside PRESPEC, as fix round 11 left it. GATES.md section 3 marks it as gate mechanics that departs
from FR1/GATES.md section 3's STEP-only line, and the top CHOICE and section 4.9 name it as a third exception. No
file changed for (g). Fix round 12 made (h) in yield_gate.py and its tests, GATES.md sections 4.1 and 4.9 and
DEVIATIONS.md's header. Nothing waits on the main session, and section 6 step 2 waits on no open item.

One more point from the ninth review needs no line (GR8-1). The 2026-12-18 correction under the failed-upload line
says a failed upload can turn SUPPLY into STOP unseen. In case 2 the change can go in any direction. GATES.md
section 4.1 says so, and that correction makes section 4.1 the rule. yield_gate.py's 2026-12-13 X3 CHOICE named one
direction too. In fix round 12 the gate lane reworded it to say such a run "could change the verdict unseen, in any
direction". A correction line under the main session's line is optional.

The docs lane passes up two points on the main session's (h) line. Neither needs a new call, and the docs lane leaves
the line as written. First, the eleventh review found that the line narrows case 3 to a kill or crash before the job
opens result.json (GR10-1). A kill or crash during or after the write gives case 3's reading too, when the
result.json put then fails as well. Since fix round 13 GATES.md section 4.1's case 3 says so. The gate can't tell
that reading from any other in case 3. Refusing it would mean refusing all of case 3, which would need a main-session
line first. Second, the line's example "(rc 0, say)" names a refusal the gate didn't have. Before (h) it refused no
unreadable result.json, at rc 0 or any other. The built gate refuses one at rc 0 too, so nothing changes. A
correction line for either point is optional.

Notes that need no call:
- PRESPEC.md and GATES.md cite design files under paper/, which is git-ignored. The public repo won't hold them.
  FR-1's gate file cites its git-ignored draft the same way.
- The shared contract's names "E", "UV_WHEEL_SHA" and "strip_fr" read as shortened forms of E1B_TEMPLATE_PATH,
  UV_WHEEL_SHA256 and strip_fr1, the names FR-1's launcher reads from its job module.

## 9. Review findings on the docs lane, 2026-12-13

- D1, F10 (launch records hold the account id): GATES.md section 4.7 and section 6 steps 5 and 16 here (step 16
  was step 15 until the second review).
- D2, F8 (a lost run could block its stage for good): PRESPEC section 8 and CHOICE 18, GATES.md sections 5 and 7,
  section 8 here. The text matches the launcher's LOST_RC.
- D3 (caller_root covers every stage): approvals.json's caller_root note, GATES.md section 8, plan.json "_status".
- JB-2, F3 (the tests' process claim): section 2.
- GR-12, F2 (stale file rows): sections 1 and 7, from the files as they stood at 08:02Z.
- F4 (--collect before closure): section 6 steps 13 and 14, and GATES.md section 7.
- F5 (rerun wording): PRESPEC section 11 now says "in multiples of 3". Section 4 here says what changes 17 to 19 add.
- F6 (status text after the freeze): PRESPEC's status now holds after the freeze. Section 0's heading says "this
  text". Section 9's heading lost "(fill at freeze)", so the five rows are the only edit left.
- F7 (the frozen text pointed to this file): the change list moved into PRESPEC section 12, inside the hashed text.
- F9 (GATES.md's header): it now says it adds one choice and marks three launcher notes. The caller_root line cites
  the design's section 3 item 4 and FR-1's approvals pattern.
- F11 (wording): PRESPEC's status says the reply also approved the four downloads. D15 is spelled out at first use
  in PRESPEC.md and GATES.md.
- Tests after the docs edits: 208 passed, 07:58Z to 08:01Z (section 2). The next run is freeze step 1.

## 10. Second review on the docs lane, 2026-12-13

- JB-8 (fr1b_job.py's own bytes): section 7 now says bake() reads none of them. The launcher still checks the file
  at --commit, and PRESPEC section 9 binds it.
- N1 (CHOICE 18 would freeze without the main session deciding): section 8 no longer frames it as a default. It
  says the route is the main session's, gives both routes with the full revert list, and holds a "not recorded"
  line. Section 6 step 2 stops until that line is dated. PRESPEC.md is unchanged, so it still says what the
  launcher does.
- N2 (the hashed record files change after the first supply --submit): GATES.md section 4.7 says launches.json is
  never edited by hand and that later stages append to it. It names the per-stage copy in runs/fr1b/inputs_<stage>/.
  Section 6 step 15 here is the new snapshot step, and the old step 15 is now step 16. Fix round 4 later allowed
  one hand edit, a record from an IN FLIGHT note (section 11, D1).
- N3 (runs/fr1b/audit/ and launch.lock weren't kept out of git): section 6 step 5 now covers them and each
  snapshot's launches.json. Step 16 names the files that get committed and the ones that never do. It also raises
  the sealed result files as a choice for the main session (section 8).
- N4 (the change list named a draft nothing binds): PRESPEC section 12's lead-in gives the draft's LF SHA-256, and
  change 20 says so. Section 4 here gives plan_DRAFT_fr1b.json's.
- N5 (approval status in the present tense): PRESPEC section 8, GATES.md section 8 and plan.json "_status" now say
  what held at the freeze and that approvals.json at HEAD records later yeses. PRESPEC section 12's change 13 and
  section 4 here list the edits. PRESPEC's status paragraph lost a "still" for the same reason. That paragraph is
  new in PRESPEC (change 6), so the change list needs no new entry.
- N6 (an unmarked launcher note in GATES.md section 7): the stage-order bullet is marked and cites the design's
  section 3 item 2 and plan.json "_supplied_condition". It lists every precondition the launcher checks. The header
  now counts four notes.
- N7: (a) section 6 step 2 says a change after step 6 is a DEVIATIONS.md row. (b) Section 4's change 1 lists the
  lifted USD 1,000 sentence and the second DELEGATED line. (c) DEVIATIONS.md cites PRESPEC's freezing paragraph and
  section 9. (d) approvals.json says the question named USD 127 as the worst case.
- Tests after these edits: 210 passed, 08:23Z to 08:26Z (section 2).

## 11. Third review and fix round 4 on the docs lane, 2026-12-13

- N1 (the lost-run route wasn't recorded): section 8 now holds the main session's dated line, word for word, with
  its own DELEGATED line. Section 1 and section 6 step 2 say the route is recorded. PRESPEC.md is unchanged. Section
  8 adds the docs lane's reading of the line against section 4's class rule.
- D1 (the docs lagged the IN FLIGHT and NotFound fixes): (a) section 6 step 10a is the recovery step. (b) GATES.md
  section 4.7 and step 16 here name the one hand edit to launches.json, adding a record from an IN FLIGHT note before
  that stage's verdict or census. GATES.md gives it its own CHOICE line. (c) Section 7 covers the lock, the live and
  fresh checks, the NotFound grace and the --collect changes. Step 11 says a NotFound read in the first hour shows
  as unknown. Since the launcher's L2 fix, the optional wait before the first --status isn't needed.
- JB-7b (the run-alone note and the import-guard tests): section 2 has the note under its command. Section 7's job
  bullet lists the two import-guard refusals.
- N8 (stale runs and file times): sections 1, 2 and 7 now give the final file times, every lane's run of this round
  and the docs lane's run on the final files.
- N9 (two GATES.md duties without CHOICE lines): section 4.7's per-stage copies and section 8's root-login duty each
  have a CHOICE line and their own DELEGATED line. GATES.md's header counts six choices and six notes, and its
  section 10 lists the six choices.
- N10 (where fr1b_design_1212.md lives): GATES.md's Paths paragraph names paper/drafts/neurips2027/paid_1212/.
- N11 (changes 13 and 17 understated): PRESPEC section 12's change 13 says two sentences on the lifted total were
  added, and that the first new sentence points to the quote under Status. Change 17 says the stdlib-check sentence
  was dropped and section 10 joined the confirmed list.
- N12 ("None exists yet" in GATES.md): it now says none existed when the file was built (2026-12-13).
- N13 (plan.json "_supplied_condition"): reworded to GATES.md section 7's list. Section 4 here logs it as change 3.
- N14 (DEVIATIONS.md's header): it names all twelve files section 9 binds and says what a change to each needs.
- GR-24, the docs half: GATES.md section 4.9 gives the route and its form, and section 4.8 the one extra census key.
  DEVIATIONS.md gives the line form and says it stands outside the table. Section 6 step 2 here points to both.
- GR-20, the docs half: GATES.md section 3 has the job.log check, with its own CHOICE line. Section 6 steps 13 and
  14 here say what --collect writes and when the gate refuses.
- Steps 5 and 16: section 8 records both main-session decisions as dated CHOICE lines, each with its own DELEGATED
  line. Steps 5 and 16 point to them.
- The third review's misstated items: section 7's DELEGATED claim is true now, with the counts. Section 2's stale
  run and section 1's stale times are fixed under N8.
- Found by the docs lane on its read-back, after the first run of this round: GATES.md section 4.9 implied the gate
  reads DEVIATIONS.md only while a line is in use. It now says the gate reads it whenever it isn't at section 9's
  value, and refuses when no line names its SHA-256, as the gate's docstring says. Step 16 now says the boot.logs are
  committed, as FR-1 committed its own, and that MANIFEST.sha256 doesn't list them. Section 3's supply bullet now
  names cells_yield.json.
- Tests after these edits: section 2's last docs-lane run.

## 12. Fourth review and fix round 5 on the docs lane, 2026-12-13

- R4-D1 (the recovery steps skipped launches.json and the second look): section 6 step 10a now follows the note's
  five steps. It reads launches.json first and adds nothing for a run id that has its record. It runs the lookup
  again no sooner than the note's time plus GONE_GRACE_H. GATES.md section 4.7 says nothing is added when the record
  is already there.
- GR4-4 (DEVIATIONS.md read as if a row lets a bound file change): its header now says a row records a difference
  and doesn't let the gate or the launcher run. PRESPEC.md, GATES.md, plan.json, launch_fr1b_aws.py, fr1b_job.py and
  the seven FR-1 and shared files can't change after the freeze. Only yield_gate.py has a route. It also says that
  once a run has launched, no file the launcher compares can change.
- DC4-1 (the lost-run line's reason clause): the main session's line is kept word for word. Section 8 now states
  plainly where it differs from PRESPEC section 4, with a worked case, and says PRESPEC and the gate govern. The
  correction line the reviewer suggests is the main session's to add, so it's an open item in section 8, not written
  here. (The main session added the correction line on 2026-12-13. See section 8.)
- DC4-2 (a lock handled late): GATES.md section 4.7 lets the record be added on any read-only lookup, the note's
  describe-instances lines or S3 and CloudTrail. Step 10a starts at once and runs the S3 and CloudTrail lookups
  whenever EC2 lists none. Section 8 has the late case as an open item. (The main session decided it on 2026-12-13 in
  its late-lock line and corrected that line on 2026-12-18. It declined an ended-instance check on 2026-12-18, item
  (d). See section 8.)
- DC4-3 (blanket DELEGATED lines): (a) GATES.md's header now says its DELEGATED line covers the restatement and none
  of the six choices, and that line stands on its own. (b) PRESPEC section 12 gives changes 17 to 19 a CHOICE line
  with its own DELEGATED line. The Status paragraph's DELEGATED line and change 8 now say they don't cover the two
  choices. Section 4 here lists the edits.
- DC4-4 (changes 4 and 9 understated): change 9 says two sentences were added. Change 4 says the main session, not
  the build lane, now writes PRESPEC.sha256.
- DC4-5 (GATES.md's top CHOICE against the "gate_deviation" key): GATES.md section 4.9 says a line in use is a
  recorded departure from SPEC that includes the key, so the top CHOICE doesn't apply to it. The top CHOICE points to
  section 4.9 as its one exception. DEVIATIONS.md repeats it.
- DC4-6 (section 3 left out the result files): section 3 says FR-1 committed its result files and FR-1b's stay local
  until the C14b addendum pre-spec is frozen.
- X3 (GATES.md section 3 overstated the job.log check): it now says a log lost between S3 and the disk can't turn a
  scored run into not run, and that a log the instance failed to upload is recorded "absent" and the run is then not
  run. The reviewer's optional rule change is an open item in section 8. (The main session decided it on 2026-12-13
  in its failed-upload line and widened it on 2026-12-18, item (c). See section 8.)
- The code lanes' notes to the docs lane: GATES.md section 4.9 now gives every bound check the gate makes first, the
  date window and the HEAD check for a line in use, and DEVIATIONS.md's LF SHA-256. It adds a launcher note on
  frozen_problems() and launch_commit_problems(). Section 6 step 3 says PRESPEC.sha256's time is written
  YYYY-MM-DDTHH:MM:SSZ. Step 8 says the dry run shows frozen-file problems. Step 12 says which --commit a later
  --submit may use. Section 7 gives the final files, the CHOICE counts and the new mechanisms. Sections 1 and 2 give
  the final file times and test counts.
- Tests after these edits: section 2's last docs-lane run.

## 13. Fifth review and fix round 6 on the docs lane, 2026-12-18

- The main session's decisions of 2026-12-13 for this round: section 8 holds each line word for word, each followed
  by its own DELEGATED line. The lost-run correction sits right under the lost-run line. Each matching open item
  moved out of "Open items".
- DC4-1 and XL5-3 (the lost-run note): the docs lane's note under the correction now says how common the scored case
  is, from the user data. job.log reaches S3 only after the job exits or in finish(), and both times before the final
  status.json. So almost every lost run has "s3_job_log": "absent" and is not run. The scored case needs a job that
  had already exited, or a finish() cut short. The worked example with four such runs is gone.
- X3, the failed-upload decision: GATES.md section 3 and a new note in section 4.1 state the refusal and its cases.
  Section 4.9 gives the ACCEPT_ABSENT form beside the GATE_SHA256 form, with the gate's checks. Section 4.8 names
  "accepted_absent", and the top CHOICE names both extra keys. DEVIATIONS.md's header gives the form in backticks
  with placeholders, so the real file holds no line the gate reads as a row. It no longer says the gate reads no
  other line.
- GR5-3 ("verbatim"): GATES.md section 4.9 and DEVIATIONS.md now say a line is recorded as written, with its
  trailing blanks and line ending dropped. That's what gate_deviation_rows() does and what its test pins.
- GR5-2, the docs half: GATES.md section 4.9 has a bullet for the gate's own HEAD check. DEVIATIONS.md says to commit
  the changed gate with its line.
- DC5-2 (GATES.md section 4.9's opening): the note now credits the main session with the GATE_SHA256 route and with
  no route for other bound files. It labels the rest as yield_gate.py's build choices, each a CHOICE line with its
  own DELEGATED line in the gate's docstring. Those are the bound checks and their order, the import origins, the
  date window, the two HEAD checks and the refusal of two lines that name one SHA-256. The failed-upload note does
  the same. GATES.md still made six choices of its own in that round (seven since fix round 7, section 14). Its
  header now counts nine notes (ten since fix round 11).
- DC5-3 and the critic's step-2 item: section 6 step 2 goes ahead only once section 8 holds no open call that would
  change a bound file, and fix round 6 settled each one. A change before step 6 redoes steps 1 to 3, and step 4 too
  when GATES.md changed. Step 3 says to write PRESPEC.sha256 on the same UTC day as the step 6 commit.
- DC5-5: section 7 says no test file has an unindented line that starts with DELEGATED. test_fr1b_job.py's one line
  that starts that way is indented, inside a docstring.
- DC4-2 and LS-1, the late-lock decision: section 6 step 10a follows the note's six steps, with the S3 files that
  count, the CloudTrail start TRAIL_SLACK_H before the note, the S3-only case and the line on when none started.
  GATES.md section 4.7 names the same files and the S3-only case. Section 7's bullet lists the six steps.
- The logs decision: section 6 steps 5 and 16 and section 3 match. Step 16 commits MANIFEST.sha256 and no log or
  status copy.
- The route decision: GATES.md section 4.9 and DEVIATIONS.md's header state it.
- Found by the docs lane: DEVIATIONS.md's header said no file the launcher reads at --commit can change after a
  launch. The launcher doesn't compare DEVIATIONS.md across launch commits (it does compare PRESPEC.md and
  PRESPEC.sha256, which are frozen), and ACCEPT_ABSENT rows go in after launches. The header now names the files it
  does compare and says a line can go in after a launch. GATES.md section 4.9's launcher note says the same. (Fix
  round 7 corrected this item, which first named PRESPEC.md as not compared too. See section 14.)
- The code lanes' notes to the docs lane are applied: sections 1, 2, 6 and 7 here, GATES.md sections 4.7 and 4.9,
  and DEVIATIONS.md's header.
- Tests after these edits: section 2's last docs-lane run.

## 14. Sixth review and fix round 7 on the docs lane, 2026-12-18

The workflow calls this round fix round 6. The main session's six lines of 2026-12-13 are still in section 8, word
for word, each with its own DELEGATED line. The round's brief also carried GR5-3, DC5-2, DC5-3, DC5-5 and XL5-3,
which fix round 6 had done (section 13). The docs lane rechecked each against the current files. It changed step 2
(DC5-3) and the opening of GATES.md section 4.9 (DC5-2), as below.
- LS6-4, XL6-3 and DC6-2 (the files the launcher compares): section 13's item said the launcher doesn't compare
  PRESPEC.md across launch commits. It does. ANALYSIS_FILES holds PRESPEC.md and PRESPEC.sha256, guards() puts them
  in its executed set, and launch_commit_problems() compares that set at every earlier launch commit. Only
  DEVIATIONS.md isn't compared. Section 13's item now says so. DEVIATIONS.md's header now names PRESPEC.md,
  PRESPEC.sha256, GATES.md and plan.json among the compared files. It says DEVIATIONS.md is read at --commit but not
  compared.
- GR6-4 (which marks DEVIATIONS.md names): its header now names the marks >, *, |, - and the backtick, as GATES.md
  section 4.9 and the gate's ACCEPT_TRY do. It adds that a line with any other start, such as a numbered or + list
  item or a heading, isn't read, so that run's refusal stands.
- DC6-1 (when the lock is deleted): GATES.md section 4.7 now says the lock is deleted once launches.json holds a
  record for every run id the note names, already there or just added from an EC2 or CloudTrail answer. It's also
  deleted once EC2, S3 and CloudTrail all find nothing. In every other case it stays. Section 6 step 10a's last
  bullet and section 7's step (6) say the same. Step 10a now calls its steps ones "whose lookups GATES.md section 4.7
  names". The launcher's docstring CHOICE still has the narrow words. That's a launcher-lane fix, so it's an open
  item in section 8. Section 8 also notes that the late-lock decision's own words read narrowly, for the main
  session. (Fix round 8 made this under the main session's decision (b). See this section's fix round 8 part.)
- DC6-3 (a failed final status.json upload): GATES.md section 4.1 and DEVIATIONS.md's header now say a failed job.log
  or result.json upload can't turn SUPPLY into STOP unseen. They add that a failed final status.json upload isn't
  covered. The user data puts result.json and job.log first, so that run gets rc "lost" and is classed as a lost run.
  The main session's decision line stays word for word. (Fix round 9 narrowed that sentence to name the second case
  it misses. See this section's fix round 9 part.)
- DC6-4 (DEVIATIONS.md's form note): the header now says each form is shown in backticks with placeholders, so the
  gate reads none of it, and a real line is written bare, from its first character. It says what a line in backticks
  does. A GATE_SHA256 line in backticks isn't one, and an ACCEPT_ABSENT line in backticks refuses. It uses "table
  row" for the table and "line" for the two kinds the gate reads, and says the gate's messages call those rows. It
  answers whether an ACCEPT_ABSENT line gets a table row. It doesn't, by a new CHOICE line with its own DELEGATED line.
- DC6-5 (a lock deleted without its steps): the item is back under section 8's open items for the main session, in
  its fix round 4 words. The docs lane's reading is gone, and the open-items lead-in no longer says fix round 6
  settled it. Step 2 now waits for it. (The main session declined the check on 2026-12-18, item (d) in section 8, so
  it's no longer open.)
- DC6-6 (no CHOICE line for the failed-upload refusal in GATES.md): GATES.md section 4.1 has one now, with its own
  DELEGATED line. Its header and section 10 count seven choices. Sections 1 and 13 here match.
- The gate lane's optional note: GATES.md section 4.9 now says the gate splits DEVIATIONS.md into lines at LF only,
  CRLF read as LF. It says a GATE_SHA256 line, like an ACCEPT_ABSENT row, is one whole line from its first character,
  written bare. Its opening names that split among the gate's build choices.
- The code lanes' other notes: XL6-1 (rc "interrupted" with an integer step and no job.log) and the launcher's
  str.splitlines() split are open items in section 8, since each would change a bound file. The launcher's lock
  CHOICE words, from DC6-1, are a third. DC6-5's item is the fourth. (The main session decided all four on
  2026-12-18. See section 8 and this section's fix round 8 part.)
- Sections 1, 2 and 7 then gave the files as they stood, the CHOICE counts (4, 27 and 66) and the test counts (53,
  139 and 248, so 440). Step 2 gave the new SHA-256 prefixes and said the open items came first.
- Tests after these edits: section 2's fix round 7 docs-lane run.

### Fix round 8 on the docs lane, 2026-12-18

This round had no new review. Its brief carried the main session's four decisions of 2026-12-18 on fix round 7's
open items, the critic's findings on fix round 7 and the code lanes' fix round 8 reports. The main session's lines
in section 8 stay word for word, each with its own DELEGATED line, and "Open items" still says none.
- (a) The DEVIATIONS.md line split, taken. The launcher lane made gate_rows_of() split at LF only, as the gate's
  deviation_lines() does. GATES.md section 4.9's launcher note now says so and credits the main session with the
  split, so its "same one route" holds. DEVIATIONS.md's header says the launcher splits the file the same way.
  Section 7 here matches.
- (b) The launcher's lock CHOICE, taken. The launcher lane reworded it in GATES.md section 4.7's own sentences, and
  a new test pins them in both files. GATES.md section 4.7 didn't change. Section 7 here says the CHOICE matches.
  The docs lane's note under the late-lock decision in section 8 said the CHOICE "still has the narrower words (an
  open item below)". That was a factual error once the launcher changed. It now says fix round 8 gave the CHOICE
  the same words. That's the docs lane's one edit inside "Decisions recorded", and it touches no main-session line.
- (c) A failed job.log put at rc "interrupted", taken. The gate lane widened absent_cases(). GATES.md section 4.1 now
  lists the case. It says finish() puts job.log on the run it interrupts whenever the file exists and keeps the job's
  last step, so an integer step means a put was tried. It named the readings that need no row and said a failed put
  there changes no class, since an "interrupted" run with no integer step wrote at most STEP 0 and a scored run whose
  rc isn't 0 fails (c1) on that rc. Fix round 8 took the sentence that a failed job.log or result.json upload can't
  turn SUPPLY into STOP without the author seeing it as true with no narrowing. The seventh review found two
  exceptions, and fix round 9 narrowed the text (this section's fix round 9 part). GATES.md sections 3 and 4.9 and
  the section 4.1 CHOICE line say the decision was widened on 2026-12-18. DEVIATIONS.md's header gives the same cases
  and reason. "Neither case" became "none of" the cases in both files, since there are three now. Sections 3, 6 step
  14 and 7 here match.
- (d) An ended-instance check, declined. No doc said the check was planned. Section 6 step 10a's last paragraph
  pointed to section 8 for it. It now says the main session declined the check and that the steps' EC2, S3 and
  CloudTrail lookups stay the guard. This section's DC6-5 item says the same.
- The fix round 7 launcher lane's notes, rechecked. Section 7 gives the launcher's 27 CHOICE lines and the note's
  six steps, with step 5 printing the S3 and CloudTrail lookups. Step 10a follows the six steps. It names the S3
  files that count (status.json, boot.log, job.log or result.json, not job.py or job.py.lock), starts CloudTrail
  TRAIL_SLACK_H before the note and keeps the lock for the author when only S3 shows a start. GATES.md section 4.7
  names the same files and the S3-only case. Fix round 7 had already made each of these, so nothing changed here.
- Found by the docs lane: step 9 said C11's live instance takes one of the G-instance quota. It now says to count
  every live instance on that quota, from any workflow, since others may have launched since.
- The gate lane's new finding, not one of this round's decisions. As it reported: in the user data's loop, CUR is set
  to the next run before rm -rf clears the last run's folder. A stop in that window could make finish() put the last
  run's job.log under the next run's prefix, with rc "interrupted" and a null step. The gate would then score that
  run from another run's STEP lines with no refusal. It would fail (c1) and be excluded, but it would count in S_c
  and in (d)'s mean hours. The gate lane named two fixes: set CUR after rm -rf in the launcher, or have the gate
  refuse an "interrupted" run whose job.log goes past its status step. Fix round 8 called either one a new call for
  the main session. The seventh review showed the window can't open in FR-1b (LS7-2, GR6R-2 and DS7-2), and the docs
  lane checked that against the code. The window needs two or more runs on one instance. FR-1b runs one.
  RUNS_PER_INSTANCE is 1 for every stage, the launcher refuses --runs-per-instance other than 1, and submit() renders
  each batch's user data with a single run id in RUNS. On a fresh instance $W/run is made only inside the loop, so a
  stop between CUR="$R" and its mkdir finds no job.log to put. So it needs no main-session call and no change to
  launch_fr1b_aws.py or yield_gate.py before the freeze. It would become a live item only if runs per instance rose
  above 1, which PRESPEC sections 2 and 8 rule out.
- Sections 1, 2 and 7 then gave the files as they stood, the CHOICE counts (4, 27 and 67) and the test counts (53,
  140 and 251, so 444). Step 2 gave the new LF SHA-256 prefixes. fr1b_job.py, PRESPEC.md, plan.json and
  approvals.json didn't change, so PRESPEC section 12's list stayed complete (section 4).
- Tests after these edits: section 2's fix round 8 docs-lane run.

### Fix round 9 on the docs lane, 2026-12-18

This round's brief carried the seventh review's findings for the docs lane, the code lanes' fix round 9 reports, and
round 5's critic and its fix1 notes to recheck. The main session's lines in section 8 stay word for word, each with
its own DELEGATED line, and "Open items" still says none.
- GR6R-1 (a failed result.json put after an lr-check abort). The docs lane checked it against the code. FR-1's job
  catches an lr-check-setup or lr-check stop inside training, writes a partial result.json with the abort reason, and
  exits 1. The gate reads the abort label only from that file, and absent_cases() counts an absent result.json only
  at rc 0. So when that put fails and the job.log put works, the gate asks for no row, and rule 3 or 4 classes the
  run where rule 2 would have made it a build failure. GATES.md section 4.1 said a failed put changes no class in the
  readings that need no row. It now names this case as the first of two exceptions. DEVIATIONS.md's header and this
  section's fix round 8 part say the same. The SUPPLY-into-STOP sentence still holds for this case, since a yield
  stage with a build failure is STOP AND ASK. But that STOP AND ASK can turn into SUPPLY or STOP unseen. A SUPPLY
  verdict launches nothing by itself, so the author's supply yes still comes before any spend. Fix round 10 replaced
  this text, since the gate now refuses the reading under decision (e). See its part.
- GR6R-1 was a new call for the main session. This bullet first said only a change to the user data in
  launch_fr1b_aws.py, a bound file, could close it. That overstated it (DS8-4, corrected in fix round 10). A gate
  read in yield_gate.py was another route, and a hand read of the boot.logs before the verdict a third. None closes
  it fully, since each misses a run whose later puts failed too. The reviewer's example: the final set_status records
  whether the job wrote result.json, so the gate can refuse one that was written but is absent from S3. A gate-only
  rule that refuses rc 1 with an integer step and no result.json would still miss an lr-check-setup abort before the
  first step, and it would catch crashes in the code that writes the result. The docs lane added one reading of its
  own for the call. Such a run's collected boot.log should hold the user data's "upload failed" line for result.json,
  unless the boot.log puts failed too. Whether a read of the boot.logs before the verdict fits SPEC section 3 was
  part of the call. The docs lane passed GR6R-1 up and didn't add it to section 8, which only the main session edits.
  Section 6 step 2 waited for it. On 2026-12-18 the main session took a gate route that reads job.log's abort line,
  decision (e) in section 8, and fix round 10 made it.
- DS7-1 (a lost run whose job.log put failed too). The docs lane checked it against the user data. At the end of a
  run it puts result.json, job.log and boot.log, then the final status.json. If an S3 outage fails both the job.log
  put and the final status.json put, S3 keeps a periodic status.json with no rc. --collect then writes rc "lost" and
  "s3_job_log": "absent", absent_cases() returns nothing for "lost", and rule 3 makes the run not run. With its
  job.log it could have been scored and excluded, so it would have counted in S_c and in (d)'s mean hours. GATES.md
  section 4.1 now names this as the second exception, and section 3 says the user data writes the final rc "unless
  that put fails too". The SUPPLY-into-STOP sentence ends "unless that run's final status.json didn't reach S3
  either". That's a little wider than the reviewer's "put failed too", since an instance that goes down right after a
  failed job.log put never tries the status put and reads the same way. Section 4.1 also says a scored lost run fails
  (c1) even when its job exited 0. DEVIATIONS.md's header has the same changes. No code changed. Fix round 10
  replaced that sentence and narrowed the reason clause under decision (f). See its part.
- LS7-2, GR6R-2 and DS7-2 (the CUR window). The fix round 8 part's bullet now says the window needs two or more runs
  on one instance, which FR-1b never has. So it needs no main-session call and no bound-file change. The gate lane's
  note stays as it reported it. Section 8 didn't change.
- DS7-4 (step 10a's last clause). It now says never to delete a lock with a note "except as these steps say". The old
  "without them" read against the steps' own second bullet, which deletes the lock with no lookup when launches.json
  already holds every record. The main session's line (d) ends with the same words, "never deleted without them", and
  so reads against its own correction line of the same day. Only the main session can add a line there, so the docs
  lane passed it up. The main session added a correction under (d) on 2026-12-18, so the two now agree.
- DS7-5. (1) Section 7 now says the fix round 8 launcher lane ran 4 mutants, not 5. (2) This section's DC6-1 item now
  says fix round 8 made the change under decision (b). (3) Section 6 step 14's broken sentence is joined, and the
  step now points to GATES.md section 4.1's two unseen cases.
- The main session's four decisions of 2026-12-18, rechecked. (a) GATES.md section 4.9 still says the launcher splits
  DEVIATIONS.md as the gate does, at LF only with CRLF read as LF. (b) The launcher's CHOICE on the note's steps uses
  GATES.md section 4.7's sentences, and its hold CHOICE now ends by deleting the lock "only when they say to". (c)
  GATES.md section 4.1 names the case and finish()'s put on an interrupted run. Its sentence now names exactly which
  case escapes. (d) No doc says an ended-instance check is open or planned.
- Round 5's fix1 notes on section 7, step 10a and GATES.md section 4.7, rechecked. Section 7 gives the launcher's 27
  CHOICE lines, its test count and the note's six steps. Step 10a and GATES.md section 4.7 name the S3 files that
  count and say a start only S3 shows leaves the lock for the author. Each was already closed, so nothing changed for
  them.
- Found by the docs lane: section 12's DC4-1, DC4-2 and X3 items still said, in the present tense, that each was an
  open item in section 8. Each now notes when the main session decided it. The main session's failed-upload line of
  2026-12-13 ends with a wider claim than GATES.md section 4.1 now makes. Fix round 7 already noted the status.json
  case under it. The docs lane left the line as written and passed the point up. The main session added a correction
  under it on 2026-12-18.
- Sections 1, 2 and 7 give the files as they stand, the CHOICE counts (4, 27 and 67) and the test counts (53, 140 and
  251, so 444). Step 2 gives the new LF SHA-256 prefixes. fr1b_job.py, PRESPEC.md, plan.json and approvals.json
  didn't change, so PRESPEC section 12's list stays complete (section 4).
- Tests after these edits: section 2's fix round 9 docs-lane run.

### Fix round 10 on the docs lane, 2026-12-19

This round's brief carried the eighth review's findings, the critic that followed fix round 9, the main session's
decisions (e) and (f) of 2026-12-18 and the code lanes' fix round 10 reports. It calls its round fix round 7. The
main session's lines in section 8 stay word for word, and "Open items" still says none.
- Decisions (e) and (f), in GATES.md. Section 3 now says what the gate keeps from job.log. For rule 3 it keeps the
  largest STEP index. Only while the status copy records "s3_result_json": "absent", it keeps the label of each abort
  line, never its text. It reads both only once the stage is closed, so the monitoring rule doesn't change. Section
  4.1 lists the four readings the refusal covers and gives each one's reason. It names the three cases left, as in
  the gate lane's final table (UNCAUGHT in test_e_f_every_reading_the_user_data_can_give_refuses_or_is_a_case_left).
  Section 4.9's bullet now names a run whose status copy and job.log show none of section 4.1's cases.
  DEVIATIONS.md's header says the same and points to GATES.md section 4.1 for the cases left. It still holds no
  ACCEPT_ABSENT or GATE_SHA256 row, and the gate's test of the real file, which refuses any line that fails as a row,
  passed.
- Misstated 0, the critic's (the lost-run reason clause). GATES.md section 4.1 and DEVIATIONS.md's header said the
  gate can't tell a lost run whose job.log put failed from an instance that went down mid-run. Under (f) it can when
  result.json reached S3. So the clause now covers only a lost run with neither file in S3, case 2.
- Misstated 1, the critic's (the first exception said the run exits 1). Under (e) the refusal holds at any rc the run
  gets after the abort line, and GATES.md section 4.1 says so. Its reasons paragraph says why. fr1_job.py prints the
  line right after it writes the partial result.json, and finish() never puts result.json.
- The SUPPLY-into-STOP sentence now holds against the gate lane's final table. A failed job.log or result.json upload
  can turn SUPPLY into STOP unseen only in case 2. In case 1 rule 3 makes the run not run with or without job.log. In
  case 3 job.log is there and the run's rc fails (c1) either way. Each case says when it can lose a build failure,
  and with it rule 1's STOP AND ASK. The brief asked to check an interrupted run with no integer step after an
  lr-check-setup abort whose job.log put failed too. That's case 1. An lr-check stop comes at log step 1 or later,
  after the job wrote step 0, so in case 1 only an lr-check-setup stop before the first step applies. The launcher
  lane's two windows, finish()'s kill with no wait and the rc 137 kill, are in case 3: after the abort and before the
  line reaches job.log. One is an instance stop while the partial result is being written, where finish() puts
  job.log without waiting for the job. The other is an rc 137 kill when the write outlasts the 120 s kill-after. (Fix
  round 11 reworded the sentence for more than one direction, GR8-1, and added "stalled" to case 3's kills, GR8-2.
  Fix round 12 took the kill inside the write out of case 3. It leaves a cut or empty result.json in S3, which is
  decision (h)'s reading, and the gate refuses it. Case 3 keeps a kill or crash before the job opens result.json, and
  since fix round 13 one during or after the write whose result.json put then fails too. See their parts.)
- DS8-2 (section 7's fix round 9 launcher line). It said 19 parser and 9 docstring mutants and that the (b) test pins
  every sentence. The lane's run had 18 parser and 8 docstring mutants, plus one unmutated control each. 16 parser
  mutants were caught, the 2 left are equivalent, and all 8 docstring mutants were caught. The test's word filter
  missed kept, clear, goes and released, so it didn't pin every sentence. Section 7 now says so. LS8-2 narrowed that
  in fix round 10, and section 7's fix round 10 launcher bullet says how. Fix round 11 pinned the rest but for one
  named gap (LT7-2 and LT7-3).
- DS8-3 (section 8's "Open items" said none while step 2 waited). The main session's own lines of 2026-12-18 close
  it. "Open items" now names GR6R-1 with GR7-1, and DS8-1, as decided, and its corrections under (d) and under the
  failed-upload line settle the two wording calls. Step 2 no longer waits. So the docs lane added no note to
  section 8. (Fix round 11 added a docs-lane note after Open items, and step 2 waited again, on DS9-1. The main
  session decided it as (g), so step 2 waits on nothing now. See fix round 12's part.)
- DS8-4 ("only a change to the user data could close it"). Section 6 step 2 and this section's fix round 9 GR6R-1
  bullet now say no lane change before the freeze could close every such loss. They name the routes: the user data, a
  gate read, or a hand read of the logs before the verdict. Each misses a run whose later puts failed too. They say
  the main session took a gate route, decision (e), on 2026-12-18. Step 2 says what the gate still can't see,
  GATES.md section 4.1's three cases left.
- Section 6 step 2 no longer waits on GR6R-1, and its prefixes are the files' LF SHA-256 after this round. Step 14
  lists the (e) and (f) refusals and the three cases left. Section 3's failed-upload bullet adds (e) and (f). Section
  8's docs-lane notes under the lost-run correction and the X3 line say what (e) and (f) now cover. The script that
  made these edits checked that every main-session line of section 8 is byte for byte as it was.
- This section's earlier parts. The fix round 9 GR6R-1 and DS7-1 bullets point to this part. The DS7-4 bullet and the
  found-by-the-docs-lane bullet note the main session's correction lines of 2026-12-18.
- Checked and left as written. The main session's (e) line says the abort line is there "whether the run then exits
  1, stalls, times out or is interrupted". Its "then" covers stops after the print, and a stop in the gap before it
  is case 3, so the line isn't wrong. Both code lanes read it the same way. The X3 correction of 2026-12-18 says a
  failed upload can still turn SUPPLY into STOP unseen in the cases left, among them a run whose final status.json
  didn't reach S3 either. That run is case 2, and case 2 is now the only case left where that can happen. So the
  plural reads wider than GATES.md section 4.1, but the line isn't wrong, and its last sentence makes section 4.1 the
  rule. The docs lane passed the point up and left the line as it is. (The ninth review's GR8-1 adds that the
  correction names one direction only. Fix round 11 passed that up as optional. See its part.)
- Sections 1, 2 and 7 give the files as they stand, the CHOICE counts (4, 27 and 71) and the test counts (53, 141 and
  267, so 461). fr1b_job.py, PRESPEC.md, plan.json and approvals.json didn't change, so PRESPEC section 12's list
  stays complete (section 4).
- Tests after these edits: section 2's fix round 10 docs-lane run.

### Fix round 11 on the docs lane, 2026-12-19

This round's brief carried the ninth review's findings for the docs lane (GR8-1, GR8-2, LT7-3, DS9-1, DS9-2 and
DS9-3) and the code lanes' fix round 11 reports. It calls its round fix round 7 and its docs lane's round fix
round 8. The main session's lines in section 8 stay word for word, and "Open items" still says none. The script that
made these edits checked that every main-session line of section 8 is byte for byte as the main session left it.
GATES.md changed once, after both code lanes had finished.
- DS9-1 (the job.log label read against a rule SPEC imports). The docs lane read FR1/GATES.md section 3. Its line
  "From job.log the gate script keeps only the largest index of the lines matching `^STEP \d+$`." is a rule for the
  gate script, and PRESPEC section 3 imports it. Decision (e) has the gate keep an abort line's label too. GATES.md
  section 3's paragraph on that read is now its own note, marked as gate mechanics, not a SPEC rule. It names
  decision (e) and the line it departs from, and it says the label only refuses a run. It now comes after the
  section 3 CHOICE, and it says that CHOICE covers only the 2026-12-13 job.log check. The top CHOICE and
  section 4.9's closing paragraph name the read as a third exception, beside "gate_deviation" and "accepted_absent".
  The header counts ten notes, two in section 3. DEVIATIONS.md's header says the top CHOICE doesn't apply to the
  read. The reviewer asked the main session first for a dated line that keeps the departure outside PRESPEC or makes
  it a PRESPEC change. Decision (e) names the files it changes, and PRESPEC.md isn't one, so the docs lane wrote the
  first reading. Section 8's new docs-lane note after Open items passes the call up, and section 6 step 2 waits for
  it. Sections 3 and 4 here say the same. PRESPEC.md didn't change. (The main session decided DS9-1 as (g) on
  2026-12-18, so step 2 and sections 3 and 4 wait on nothing now. See fix round 12's part.)
- GR8-1 (one direction only). GATES.md section 4.1's closing paragraph now says that in cases 1 and 3 a failed upload
  changes no class or cell unless it loses a build failure. In case 2 a run that had reached STEP 101 or more leaves
  S_c and the mean hours. So, other than by losing a build failure, a failed upload can change the decision unseen
  only in case 2. There it can turn SUPPLY into STOP or STOP into SUPPLY, change c*, or drop S_c below 6. The
  review's probe showed the STOP-into-SUPPLY direction. The section 4.1 CHOICE's reason now says such a run "could
  change the verdict". DEVIATIONS.md's header says the same. Section 1 and section 6 step 2 here match. The main
  session's 2026-12-18 correction under the failed-upload line and yield_gate.py's X3 CHOICE still name one
  direction. The first is a main-session line and the second is the gate lane's, so section 8's docs-lane note passes
  both up as optional. (Fix round 12 replaced the list of changes with "any direction" and one example, DS10-1. See
  its part.)
- GR8-2 and DS9-2 (1) (case 3's kills). The docs lane checked the user data and FR-1's job. Once training stops, the
  job sets SIGTERM to SIG_IGN. The watchdog sends TERM to timeout, which passes it on and kills the job 120 s later.
  The user data then records rc "stalled". Case 3 now says the job may be killed after the abort and before it prints
  the line, at rc 137, or "stalled" when the watchdog's TERM came first. (Fix round 13 made the TERM sentence exact.
  The job ignores TERM after a first TERM, and from the line after its training block. See its part.)
- DS9-2 (2) ("loses nothing"). Without the result file the gate leaves the run's onsets null, its health detail
  changes, and fill_pre_spike_equal() sets pre_spike_equal to null for both runs of its yield unit. The class and the
  cell don't change. Case 3 now says a signal or other label "changes no class or cell". The closing paragraph still
  holds, since hours come from instance_hours.json and none of those fields enters rules 1 to 5.
- LT7-3 (the fix round 10 pin). Section 7's fix round 10 launcher bullet now says the test pinned the note-steps
  CHOICE's last part, from "The lock is deleted once" to its DELEGATED line, and checked the earlier sentences with a
  word filter only. This section's DS8-2 bullet and section 7's fix round 9 launcher bullet say the same. The
  launcher lane fixed LT7-2 this round, so section 7's new fix round 11 bullet describes the wider pin and the one
  gap left.
- DS9-3. (a) The fix round 10 part's bullet on the launcher lane's two windows now says "after the abort and before
  the line reaches job.log", and it names both windows. (b) Section 8's docs-lane note on how common the scored case
  is now says (e) also covers a lost run whose job.log in S3 has an lr-check abort line and whose result.json S3
  lacks. (c) Section 4's last paragraph now covers fix rounds 10 and 11.
- The brief's standing asks, rechecked. Fix round 10 had made each: (e) and (f) in GATES.md sections 3 and 4.1 and
  DEVIATIONS.md's header, the critic's misstated items 0 to 3, step 2 no longer waiting on GR6R-1, and DS8-3. The
  docs lane rechecked them against the files and changed only what this round's findings asked.
- The launcher lane's naming note. Its test file now calls the review behind LS8-1 and LS8-2 the eighth and the one
  behind LT7-1 and LT7-2 the ninth. That's this file's count, so nothing needs aligning. The gate lane's count note:
  section 7 gives 271 gate tests and section 1 gives 465 in all. Section 2's earlier lines record earlier runs, so
  they stay. Section 13's DC5-2 item notes the ten notes.
- Sections 1, 2 and 7 give the files as they stand, the CHOICE counts (4, 27 and 71) and the test counts (53, 141 and
  271, so 465). Step 2 gives the new GATES.md prefix. fr1b_job.py, launch_fr1b_aws.py, yield_gate.py, PRESPEC.md,
  plan.json and approvals.json didn't change, so PRESPEC section 12's list stays complete (section 4).
- Tests after these edits: section 2's fix round 11 docs-lane run.

### Fix round 12 on the docs lane, 2026-12-19

This round's brief carried the main session's decisions (g) and (h) of 2026-12-18, the tenth review's findings for
the docs lane (DS10-1 and DS10-2) and the code lanes' fix round 12 reports. It calls its round fix round 8. The main
session's lines in section 8 stay word for word. The script that made these edits checked that every main-session
line of section 8 is byte for byte as the main session left it. GATES.md changed once, after both code lanes had
finished.
- (g), DS9-1. PRESPEC.md didn't change. Section 8's docs-lane note after Open items now says DS9-1 and GR9-1 are
  decided as (g) and (h) and nothing waits. Section 6 step 2, sections 3 and 4 and section 7's closing lines no
  longer wait on DS9-1. Section 1's PRESPEC.md row says (g) keeps the section 9 fill the only edit left.
- (h), GR9-1. GATES.md section 4.1 lists (h)'s reading as the fifth failed-upload reading, named as the gate's
  refusal names it: "s3_result_json": "present" at any rc while screen_read.load reads the collected result.json as
  unreadable. A new paragraph says why. Once training stops the job ignores TERM, so a kill or a failed write inside
  json.dump leaves a cut or empty file, and the end-of-run put uploads it. It says the gate opens each result file
  whose status copy records "present" through load alone, once the stage is closed, and keeps only whether load read
  it. FR1/GATES.md section 3 allows that read, so section 3 here didn't change. The row paragraph adds that rule 2
  has no label to read in a file load can't read either. The CHOICE's reason adds "or with a cut one". Section 4.9's
  bullet on when the check runs gives the new order. The record and commit checks, and the census's stamp check,
  refuse first, with no result file opened. The failed-upload check runs next, before any result value is used for a
  class. Section 4.9's row-naming bullet now says "status copy and collected files". DEVIATIONS.md's header names (h)
  as the fifth reading. (Fix round 13 made the TERM sentence exact, GR10-2. See its part.)
- (h) and case 3. Case 3 now says a kill or crash gives its reading only when it comes before the job opens
  result.json. One while the job writes the file leaves a cut or empty one, which is (h)'s reading and refuses. It
  adds a crash between the abort and the print, which exits 1 with no abort line. An instance stop stays in case 3
  anywhere in that gap, since finish() never puts result.json. Case 1 now says its result.json is absent or one load
  reads. The lead-in to the cases left says an unreadable result.json is in none of them. The cases left match the
  gate lane's final table (UNCAUGHT), 46 readings. Case 1 has 2, with result.json absent or readable. Case 2 has 2,
  at STEP 250 or with no step. Case 3 has 42, at seven rcs, two steps and three kinds of job.log. (Fix round 13
  dropped the "only". A kill or crash during or after the write gives case 3's reading too, when the result.json put
  then fails as well, GR10-1 and DS11-1. See its part.)
- DS10-1 (the list of what case 2 can change). GATES.md section 4.1's closing paragraph now says the change can go in
  any direction. Its one example: dropping a scored lost run whose hours are a bound, not a measured end, can make
  (d) measured. That can turn the STOP AND ASK of section 4.6's rule 3 into SUPPLY. DEVIATIONS.md's header says the
  same. Section 1's GATES.md and DEVIATIONS.md rows, section 6 step 2 and section 8's docs-lane note say "any
  direction".
- DS10-2. This section's DS8-3 bullet now points here, since step 2 waited again on DS9-1 after fix round 11 and (g)
  ended that. Section 7's closing lines give fix round 11's end as the code lanes' last run end times, 02:42Z and
  02:57Z, not the test files' times. The fix round 10 part's bullet on the launcher lane's two windows now says the
  rc 137 kill inside the write is (h)'s reading.
- The gate lane's contract items. Section 7's gate bullets that said a failed-upload refusal comes before any result
  file is read now say before any result value is used for a class. Its bound-check bullet still holds, since the
  bound checks open no result file. Section 7 gives 73 CHOICE lines and 322 gate tests. The launcher lane's item is
  section 7's new fix round 12 launcher bullet.
- The push and stamp steps. Section 6 has a new step 7a. Before any push the main session clears every commit ahead
  of origin against the author's hold rules. The brief named d8b00fe, the contract files, as unpushed. At about
  05:05Z it was already on origin, and HEAD was origin's commit, so none waited. Step 4 now says the ots client has
  to start first. The docs lane ran `ots -h` at about 05:10Z, and it failed at import: python-bitcoinlib found no
  OpenSSL library.
- Checked and left as written. The main session's (h) line says "If the gate already refuses some of these readings
  (rc 0, say), it keeps that refusal". Before (h) the gate refused no reading for an unreadable result.json alone, at
  rc 0 or any other. The only overlap is (f)'s lost run with no job.log, where the refusal names both and one row
  covers both. The sentence is conditional, so it does no harm. The docs lane passed the point up and left the line
  as it is.
- Sections 1, 2 and 7 give the files as they stand, the CHOICE counts (4, 27 and 73) and the test counts (53, 141 and
  322, so 516). Step 2 gives the new GATES.md and yield_gate.py prefixes. fr1b_job.py, launch_fr1b_aws.py,
  PRESPEC.md, plan.json and approvals.json didn't change, so PRESPEC section 12's list stays complete (section 4).
- Tests after these edits: section 2's fix round 12 docs-lane run.

### Fix round 13 on the docs lane, 2026-12-19 and 2026-12-21

This round's brief carried the eleventh review's findings for the docs lane (GR10-1, GR10-2 and DS11-1 to DS11-4) and
the code lanes' fix round 13 reports. It calls its round fix round 8, as fix round 12's brief did, and its docs
lane's round fix round 9. The lane's first run edited GATES.md section 4.1 on 2026-12-19 at 06:21:47Z, after both
code lanes had finished, and ran the tests that reach the docs (section 2). It stopped before it edited this file or
DEVIATIONS.md. The lane's second run, on 2026-12-21, read that edit against fr1_job.py and the user data and kept it
as it stood. It made the edits to this file below and ran those tests again. GATES.md changed once in this round.
PRESPEC.md, DEVIATIONS.md, plan.json and approvals.json didn't change. The main session's lines in section 8 stay
word for word. The script that made these edits checked that every main-session line of section 8 is byte for byte as
the main session left it.
- GR10-1 and DS11-1 (case 3's "only when"). The end-of-run put is `[ -f "$RES" ] && put "$RES" "$B/result.json"`, and
  put() only echoes a failure and goes on. So a kill or crash during the dump, or after a whole dump and before the
  abort line prints, gives case 3's reading when that put then fails. S3 then holds job.log with no abort line and no
  result.json. Case 3 now says a kill or crash gives its reading when it comes before the job opens result.json. One
  while or after the write gives it only if the result.json put fails too. Otherwise the put uploads the file. A cut
  or empty file is the fifth reading, which the gate refuses, and a whole one gives rule 2 its label. The cases left
  and their 46 readings don't change, since the gate can't tell this route from any other in case 3. The main
  session's (h) line narrows case 3 the old way. The docs lane left it as written and passed the point up
  (section 8's docs-lane note).
- GR10-2 (when the job ignores TERM). fr1_job.py sets TERM to be ignored in two places: in its TERM handler, after a
  first TERM, and on the line after its training block. GATES.md section 4.1's fifth-reading paragraph now says so,
  and case 3 says the job ignores TERM after that window. Case 3 adds the review's route (b). A first TERM that lands
  after the job caught an lr-check-setup or lr-check stop, and before that line, ends the job through its handler
  with no result.json and no abort line. The closing paragraph names the review's route (a) once, as a residual in
  FR-1's bound job that the gate can't see. A first TERM while the stop is still unwinding out of training replaces
  it, so both files say signal and rule 2 doesn't fire. fr1_job.py is bound, so neither route can be closed there.
  yield_gate.py's (h) CHOICE still says "Once training ends, fr1_job.py ignores SIGTERM". Mirroring the fix there is
  the gate lane's edit, so the docs lane passed it up. Section 7 and step 2 say so. (The main session made that
  edit on 2026-12-21. See this section's last part.)
- The cases left still match the gate lane's final table (UNCAUGHT): 46 of the 267 readings, 2 in case 1, 2 in case 2
  and 42 in case 3. Every reading with an unreadable result.json refuses.
- DS11-2. Section 6 step 14 now lists decision (h)'s refusal after (e)'s and (f)'s. It also names the TERM route the
  gate can't see.
- DS11-3. Section 8's docs-lane note on how common the scored lost run is now names three lost-run readings, (h)'s
  among them. The note under the X3 line adds (h). The main-session lines around them didn't change.
- DS11-4. This section's fix round 11 DS9-1 bullet now points to fix round 12's part, since step 2 no longer waits.
  Its GR8-1 and GR8-2 bullets, and fix round 12's two (h) bullets, point to the part where their wording changed
  since.
- DEVIATIONS.md needed no change. Its header names (h)'s reading as the gate's refusal names it. Its sentence on what
  case 2 can change already says any direction, with one example (fix round 12). It doesn't restate case 3's causes
  or when the job ignores TERM.
- The launcher lane's contract item. Section 7's fix round 12 launcher bullet now points to a new fix round 13
  bullet. That bullet says the user-data test pins FR-1's whole user-data text and takes $B and $RES with or without
  braces.
- The gate lane's contract item, the main session's (h) line's example "(rc 0, say)". Fix round 12's part had already
  passed it up. Section 8's new docs-lane note names it beside GR10-1's point.
- The push and stamp steps. Step 7a says the main session clears every unpushed commit ahead of origin before any
  push. The brief named d8b00fe as unpushed, and it's already on origin. On 2026-12-21 at about 21:53Z this clone's
  refs had HEAD, origin's branch and origin's main all at d49dc8b. No fetch had refreshed them. Step 7a now adds that
  main is kept at this branch's commit. Step 4 says `ots -h` still failed at import on 2026-12-21 at about 21:54Z.
- Sections 1, 2 and 7 give the files as they stand, the CHOICE counts (4, 27 and 73) and the test counts (53, 141 and
  322, so 516). Step 2 gives the new GATES.md prefix. fr1b_job.py, launch_fr1b_aws.py, yield_gate.py, PRESPEC.md,
  plan.json and approvals.json didn't change, so PRESPEC section 12's list stays complete (section 4).
- Tests after these edits: section 2's fix round 13 docs-lane runs.

After fix round 13: the critic's round and the main session's edits (2026-12-21 and 2026-12-22 UTC). The critic ran
both suites on fix round 13's files: 516 passed for FR-1b, and 235 passed with 1 skipped for FR-1. It left one edit
before the freeze, GR10-2 in yield_gate.py. The main session made it instead of the gate lane.
- yield_gate.py's (h) CHOICE now says that after a first SIGTERM fr1_job.py ignores any later one, that it also
  ignores SIGTERM from the line after its training block, and that only then does it write result.json. That's what
  GATES.md section 4.1 says. A comparison of the two versions' syntax trees found one difference, the docstring. The
  CHOICE and DELEGATED counts stay at 73. The LF SHA-256 went from d11318479411945b to 628636f85c78efc4 (prefixes).
- This file: section 1's yield_gate.py row, section 6 steps 2, 4 and 7a, section 7's closing lines, a dated
  main-session correction under decision (h) in section 8 (GR10-1's point and the "(rc 0, say)" point), and this
  part. The docs-lane note after Open items that passed both points up stays as written.

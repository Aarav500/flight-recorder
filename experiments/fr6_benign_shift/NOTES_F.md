# Lane F build notes: FR-6 lean-30 (C25, block 5)

Built 2026-12-18 from FR-6's design of 2026-12-12 (a local design note that isn't public) and
`experiments/PAID_BUILD_1218_CONTRACT.md` (cited "contract x.y"). Nothing here was launched, downloaded or spent. No
AWS call was made and no file under `runs/` was read. The tests use a fake `aws` and synthetic fixtures only.

## Files

| File | What it is | Contract |
|---|---|---|
| `fr6_job.py` | E1b's job with the rider blocks and FR-6's blocks; `render()`, `bake()`, the plan | 2.3, 2.4, 3.2 |
| `fr6_methods.py` | M1 to M4b, their code a byte copy of C22's (M5 is C18's own code) | 7.3 section 4 |
| `launch_fr6_aws.py` | one run an instance; plan, dry run, submit, status, collect | 3.2, 3.4, 3.5, 5, 6, 8 |
| `smoke_gate.py` | the smoke's checks, verdict in `runs/fr6/smoke_gate.json` | 5, 7.4 |
| `analyze_fr6.py` | H6, the control gate and the secondary rows, one run file at a time | 7.3, 7.4 |
| `PRESPEC.md` | the draft pre-spec, first line `DRAFT, NOT FROZEN` | 1, 7.3 |
| `approvals.json` | the `fr6` cell (USD 120), empty `caller_root`, `neutrality_override` and `smoke_rerun` | 6 |
| `DEVIATIONS.md` | empty, with the `pins-deviation` and `not-run` row formats | 8 |
| `tests/` | Lane F's tests (9.4), fake `aws` on PATH, fixtures in a temp folder | 9, 9.4 |

## How the pieces depend on other lanes

- Lane D's `experiments/e1b_replication/riders/rider_bundle.py` (contract 2.5) arrived while this lane was building.
  `fr6_job.bake()` and `render()` import it when called. One test renders through it, and another through a labelled
  test double that implements only the four functions `render()` calls, so the render rules are tested either way.
- Lane D's stub harness (`riders/testing/stub_job.py`, contract 9.2) arrived too. `tests/test_fr6_stub_harness.py`
  runs FR-6's smoke job on it for 20 steps, plus two broken copies of the job that the step-check and the order-check
  must stop. Lane D's stub trainer has no `shuffle_dataset` attribute, which TRL's GRPOTrainer has (TRL_FACTS_1218.md
  Q9), so FR-6's order-check would stop every stub run. `tests/fr6_stub_launch.py` adds that one attribute at the edge
  (TRL's default True, with a seeded permutation of the rows when True) and changes nothing in the job. If Lane D adds
  the attribute to its stub, the shim can go. The schedule assertion is also tested in isolation.
- `smoke_gate.py` reads the logging fields from each LOG row, so it relies on `finish()` merging them into LOG
  (contract 2.9). If Lane D merges them elsewhere, its G5 and G6 checks need the new location.
- `analyze_fr6.py` reads E1b's committed `experiments/e1b_primary_results.json` for the twin list, the data manifest
  and the two registered time-matched thresholds.

## Delegated choices

Each line below is also in PRESPEC.md section 11 where it touches the analysis or a run.

- The pre-spec file is `PRESPEC.md` (contract 1), not the brief's `PRESPEC_DRAFT.md`.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; the author hasn't read the final text
  and can veto it.
- The launcher's default mode is the dry run (contract 4.4 and its CHOICE line in contract 11). `--plan` makes no AWS
  call and no bake.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; the author hasn't read the final text
  and can veto it.
- Controls and S-task can go in one `--submit` as positional stages (`controls stask --submit`), which contract 5's
  "36 runs in one --submit" needs. The smoke goes alone.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; the author hasn't read the final text
  and can veto it.
- A root caller is accepted for the dry run, `--status` and `--collect` (all read-only or downloads), because
  contract 6 puts the root rule at `--submit`. FR-1's `caller_problem()` is copied unchanged and called with
  allow_root true outside `--submit`.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; the author hasn't read the final text
  and can veto it.
- D15 and the "no instance up" rule refuse `--submit` only. `--plan` and the dry run print them as "AT --submit".
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; the author hasn't read the final text
  and can veto it.
- The money is checked once per `--submit` (earlier launches plus n x COUNT_H). It isn't re-checked per run, since a
  re-check would count this launch's own instances at their timers and refuse the 36-run submit contract 5 allows.
  The launch lock keeps other submits out meanwhile.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; the author hasn't read the final text
  and can veto it.
- The smoke's 75 min timer splits 45 min job timeout, 60 min backstop after boot and 15 min boot slack (contract 3.2
  leaves the split to Lane F).
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; the author hasn't read the final text
  and can veto it.
- The probe follows the task trained on at the step before it; the per-step trace goes in `out["fr6"]`; shuffle is
  turned off after the GRPOConfig call and checked on the built trainer.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; the author hasn't read the final text
  and can veto it.
- Seeds are checked against every used set in `fr6_job.plan_of()` (design section 4).
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; the author hasn't read the final text
  and can veto it.
- `approvals.json`'s `fr6` note carries the whole question, so the file reads on its own, and its
  `neutrality_override` note names FR-6's controls and S-task in place of the replication's main queue.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; the author hasn't read the final text
  and can veto it.
- The analysis copies E1, E1b and C22 definitions instead of importing them, each checked by a test against its
  source.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; the author hasn't read the final text
  and can veto it.
- The exclusion rule of PRESPEC section 5, and the control gate over usable controls.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; the author hasn't read the final text
  and can veto it.
- `smoke_gate.py` computes the reward-SD crosscheck and the implied denominator itself from LOG, COMPS and the tapped
  advantages, following `grpo_stats`, rather than reading a flag.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; the author hasn't read the final text
  and can veto it.
- The memory check (must-rule 5) in `analyze_fr6.py` uses GlobalMemoryStatusEx on Windows and /proc/meminfo
  elsewhere.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; the author hasn't read the final text
  and can veto it.

## Fix round, 2026-12-18 (review findings R1-4, R1-5, R2-2, R2-6, R2-7, R2-8)

- R1-4. A capacity miss left `job.py` and `job.py.lock` under the run's prefix, and the next `--submit` refused the
  run for good. Now `prefix_problems()` counts only keys other than those two uploads, as FR-1b counts only files the
  instance writes. The tag scan and the "no instance up" rule still guard against an unrecorded instance. A test
  runs a second `--submit` after a miss and expects one launch.
- R1-5. A tag scan error escaped as a raw traceback that could hold the caller's ARN. `main()` now redacts every
  message, as the replication's launcher does. The dry run and `--submit` turn a tag scan error into a refusal, and
  `--status` prints a redacted WARNING and exits 1.
- R2-2. PRESPEC section 4 now states M4b's window, the minimum counts and the 1e-12 floors, and section 11 has their
  CHOICE and DELEGATED line.
- R2-6. The C22 byte-copy test failed on a comment C22 changed. The region's code is now compared through its AST,
  without comments or docstrings, and its bytes only while C22's file keeps the recorded hash. The stale
  `m5_factory` comment was re-copied as `m5_make`, so `COPIED_FROM_SHA256` and PRESPEC's two hash mentions moved to
  `2a1dded1...`. No code changed.
- R2-7. The production analysis now checks its own files against their pins before reading any run (`pins_problems`).
- R2-8. Free memory that can't be read now refuses the production analysis. Fixture mode goes on with a note.
- Found while fixing. A sentence first written into PRESPEC section 7 for R2-7 held the freeze marker word, which
  the launcher and the analysis refuse anywhere in PRESPEC.md, so no freeze could have passed. The integration suite
  caught it, the sentence was reworded, and a test now refuses the word on any line but the first.

Choices in this round:

- The prefix rule refuses any key other than the launcher's two uploads, which is a little stricter than FR-1b's
  status.json-only rule. A stray key of any name then still blocks a relaunch.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; the author hasn't read the final text
  and can veto it.
- `--status` runs the tag scan even with no launch record, since a submit killed after RunInstances leaves none. A
  failed scan exits 1.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; the author hasn't read the final text
  and can veto it.
- The analysis checks the pins of the three files it runs (`analyze_fr6.py`, `fr6_methods.py`, `fr6_job.py`), not
  every pin. The launcher checks every pin at each `--submit`. It reads PRESPEC.md and DEVIATIONS.md from the working
  tree and refuses unless both are committed at HEAD unchanged, so an uncommitted pins-deviation row can't move a
  pin.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; the author hasn't read the final text
  and can veto it.
- The C22 code comparison drops docstrings as well as comments, so a reworded docstring in C22's unfrozen folder
  doesn't fail FR-6's suite. A code change still fails, and so does any difference in the scores of the test series.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; the author hasn't read the final text
  and can veto it.
- `fr6_methods.py` was re-copied from C22's current file, so the copy's comment names a function that exists.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; the author hasn't read the final text
  and can veto it.

## Fix round, 2026-12-19 (critic blockers F1 to F4 and FR-6's minors)

- F1 (finding R1-6). Lane D fixed this on the host side in the same round: `host.UPD_KWARGS` now builds the meter with
  `track_memory` on, so a GPU smoke writes a number on every row. G6 memory keeps the README's rule (a number of at
  most 0.2 GB on every row). An all-None branch was written first and then dropped on Lane D's advice, since on a
  GPU all-None would mean the meter never measured. A new unit test reads host.py's source and fails if
  `UPD_KWARGS` stops turning `track_memory` on, so the two can't drift apart unseen.
- F2 (Lane T's note on finding R3-4). `smoke_gate.implied_denominator` is now Lane T's least-squares fit,
  sum(c A) / sum(A^2), copied from `experiments/fr_logging_v2/grpo_stats.py` lines 220-249, at Lane T's default tol
  of 1e-12. The old copy averaged per-member ratios, and a completion at its group's float32 mean could move it by
  0.03. Tests now use the review's float32 input and a float16 group saturated near 1, with TRL's float32 advantage
  re-implemented in numpy as Lane T's tests do.
- F3 (finding I-2). G6 upd_norm needs a positive update only on rows that aren't tied and on every row after the
  first positive update. A zero update on a tied row before any update passes. Every row still needs a finite value
  of at least 0.
- F4 (finding I-1, FR-6's side). `launch_fr6_aws.neutrality_problem` now takes the launch commit and judges the
  verdict with Lane D's `rider_bundle.neutrality_problems`. The gate's pin comes from `riders/PRESPEC.md` at that
  commit through `rider_bundle.riders_freeze_problems`, which also must find no problem there. The gate's LF SHA-256
  at that commit is the `gate_at_commit` input. FR-6's own pins of `neutrality_gate.py` and `riders/PRESPEC.md` must
  agree. `bake_all` passes `--commit`. A filled `neutrality_override` cell still releases the launch on its own, as
  contract 6 says.
- FR-6's pins. PRESPEC.md section 8 gained four TO-FILL rows: `riders/neutrality_gate.py`, `riders/PRESPEC.md`,
  `riders/check_prompts.py` and `probe/check_pairs.py`. `REQUIRED_PINS` names them, so a freeze without them refuses.
- The bake (critic minor 6, finding B5). `fr6_job.bake` runs Lane D's `check_prompts.py` and `check_pairs.py` on the
  rider data committed at the bake commit before any rider-on job and refuses on a failure. The two scripts must
  equal their blobs there. Neither check was changed or weakened. With the empty files that shipped first, every bake
  refused, as B5 asks. The 24 prompts and 24 pairs went in on 2026-12-22, and both checks pass on them.
- Critic minor 4. PRESPEC section 0's C25 and calibration-set CHOICE lines now have their own DELEGATED lines.
- Public-file rule. The cites of local files in the git-ignored folder in PRESPEC.md, NOTES_F.md, `fr6_job.py`,
  `analyze_fr6.py` and `fr6_methods.py` now name them in words, as does the skip message in
  `tests/test_analyze_fr6.py`. The `fr6_methods.py` line is in its docstring, outside the region copied from C22.
  That test still builds the local module's path in code, because it compares `dev_two` with it.

Choices in this round. Each is also in PRESPEC.md section 11, where the first four are spelled out.

- CHOICE (made after the data): G6 upd_norm needs a positive update only where one is expected (F3).
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; the author hasn't read the final text
  and can veto it.
- CHOICE (made after the data): G6 memory keeps the README's rule, a number of at most 0.2 GB on every row, with Lane
  D's meter on (F1).
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; the author hasn't read the final text
  and can veto it.
- CHOICE (made after the data): the implied denominator is Lane T's fit at its default tol 1e-12, not the review's
  1e-3 (F2).
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; the author hasn't read the final text
  and can veto it.
- CHOICE (made after the data): the gate's pin is read from `riders/PRESPEC.md` at FR-6's launch commit, and FR-6's
  own two pins must agree with it. HEAD is used only when a caller names no commit (F4).
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; the author hasn't read the final text
  and can veto it.
- CHOICE (made after the data): FR-6 pins the riders' pre-spec, the gate and the two checks, and every rider-on bake
  runs both checks once per set of bytes in a process.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; the author hasn't read the final text
  and can veto it.

## Fix round, 2026-12-22 (a second critic's findings F-1 to F-8, S-1 and S-2)

A critic that hadn't built any of this read both folders. Each finding was checked in the code first, and each fix
has a test that failed before it.

- F-1. M5 was still out though C18 and C22 had frozen. It's in now: C18's own `c18_common.py`, imported by path,
  fitted the way C22's `m5_make` does. Neither C18 nor C22 had run on a real run, so nobody had seen how M5 does.
- F-2. A smoke lost to a dead instance would have ended FR-6, since its seed launches once. There's one rerun now, at
  seed 1298, behind the empty `smoke_rerun` cell. `smoke_gate.py` and the launcher both go by the last smoke launched.
- F-3. After a wave with two runs at their timers, the other 28 together went over the line and nothing smaller could
  be asked for. `--max-runs=N` takes the first N unlaunched runs in plan order.
- F-4. PRESPEC section 6 allowed one later `--submit`, and the quota makes several likely. It allows them now, each
  after every earlier instance has ended.
- F-5. `analyze_fr6.py` would have written a verdict on whatever was in. It refuses until all 36 planned runs are
  launched and collected, or a `not-run` row in DEVIATIONS.md names the ones that never launched.
- F-6. The smoke gate never looked at the two channels H6 rests on. It checks that each was a finite number on every
  row (yes or no, no value kept) and that the job log has no PROBE_ERR line.
- F-7. `experiments/e1b_primary_results.json` names the 48 twins and wasn't pinned. It is now, and the analysis
  checks it.
- F-8. The analysis read PRESPEC.sha256 more strictly than the launcher, so a comment or time line would have passed
  one and not the other. Both use the launcher's rule.
- S-1. FR-6 freezes after the replication's smoke legs have run. Read leg B's median `upd_hook_s` against its step
  time first: 1.6940 h assumes the riders cost little.
- S-2. PRESPEC section 6 now says 1.6940 h is a planning figure and what happens when runs take longer.

Choices in this round, each also in PRESPEC.md section 11:

- CHOICE (made after the data): M5 in, with C22's form (F-1).
  DELEGATED 2026-12-22: chosen by the assistant on the author's instruction; the author hasn't read the final text
  and can veto it.
- CHOICE (made after the data): no verdict on part of the runs (F-5).
  DELEGATED 2026-12-22: chosen by the assistant on the author's instruction; the author hasn't read the final text
  and can veto it.
- CHOICE (made after the data): one smoke rerun, and `--max-runs` (F-2 and F-3).
  DELEGATED 2026-12-22: chosen by the assistant on the author's instruction; the author hasn't read the final text
  and can veto it.
- CHOICE (made after the data): the smoke gate's two new checks (F-6), and three more pins (F-1 and F-7).
  DELEGATED 2026-12-22: chosen by the assistant on the author's instruction; the author hasn't read the final text
  and can veto it.

## Fix round, 2026-12-23 (before the freeze, after the replication's freeze and its trial legs)

- H-1. `earlier_cost()` counted a finished instance at its 245-minute timer unless AWS gave an end time, and AWS
  gives none for an instance that powers itself off, as each of these does. That's what the replication's three trial
  legs showed (its DEVIATIONS.md, 2026-12-22). At USD 7.66 a finished run, the 36 runs fitted the USD 120 line only
  in one `--submit`. In waves of 5, 8, 13, 16, 24 and 32, the line let 15, 16, 18, 16, 24 and 32 of them go.
  `--status` now reads the last `exit` line of the run's own boot.log when AWS gives no end time, and counts to it
  plus 3 minutes, at most the timer. With neither, the timer still counts. A figure counted at the timer is replaced
  if the log can be read later. Four tests failed before the change. The line is on all four of the replication's
  trial-leg logs.
- H-2. S-1's question is answered: PRESPEC section 6 has the riders' measured cost.
- H-3. The plan names the verdict file the launcher reads (`neutrality_b2.json`) and says the gate's pin is the one
  after the replication's PIN rows. The code already did both.
- H-4. PRESPEC section 0 has what was seen on 2026-12-23: C17's and C13's findings on gradient norm. Section 3 says
  what six controls can see, and what the paper says if H6 holds on gradient norm.
- H-5. The 24 pins are filled. `test_the_plans_pins_are_the_files` fails when a pinned file changes. The integration
  suite makes its own draft form of the plan, so it runs the same before and after the freeze.
- H-6. A separate review read the plan against the code before the pins went in. Each finding was checked in the code,
  and each code fix had a test that failed before it. The reviewer then read the fixes, and one dead end came out of
  that: a smoke with return code 0 and no result file could be neither judged nor rerun.
  - The smoke gate's 10% limit on the logging's own time would have failed a healthy smoke. The trial legs measured
    11.6 to 11.9%. It's 20% now.
  - A failed S3 listing was read as a run with no files. Collect now leaves that run for the next time.
  - Collect could run before an instance's last boot.log upload, and every later collect of the stage would then have
    refused. It now waits for every instance to end.
  - The analysis took a status copy on disk as collected. It now needs the manifest's line and a return code.
  - The verdict's words said more than section 3 allows, and a channel with no usable run read as a null.
  - The rerun was open to a smoke nobody had judged. It now needs a loss, a return code other than 0, a missing
    result file or a FAIL.
  - A result file cut short by a collect that died blocked the stage. One the manifest doesn't list is replaced now.
  - Text: C17's windows and confound, the directions of M2 and M4a, and section 6's figures with the 3 minutes a run.
- `rider_bundle.riders_freeze_problems` reads the replication's REGISTERED.json and DEVIATIONS.md at FR-6's launch
  commit. A later row there that moves a rider's pin stops FR-6's launches until FR-6 has its own row for it.
- Wording: the DELEGATED lines say "the author", and section 10 quotes the author's second answer of 2026-12-18.

Choices in this round, each also in PRESPEC.md section 11:

- CHOICE (made after the data): hours from the instance's own log (H-1).
  DELEGATED 2026-12-23: chosen by the assistant on the author's instruction; the author hasn't read the final text
  and can veto it.
- CHOICE (made after the data): the paper's words if H6 holds on gradient norm (H-4).
  DELEGATED 2026-12-23: chosen by the assistant on the author's instruction; the author hasn't read the final text
  and can veto it.

- CHOICE (made after the data): the 20% limit, what counts as collected, and the verdict's words (H-6).
  DELEGATED 2026-12-23: chosen by the assistant on the author's instruction; the author hasn't read the final text
  and can veto it.

## Open for the main session

- Settled at the freeze: `tests/test_analyze_fr6.py` builds the path of the git-ignored analysis module, to compare
  `dev_two` with it. The test stays, since E1's committed code names that module too, and it skips without the file.
- Done: the replication's freeze and its trial legs (2026-12-22 and 23), which FR-6's freeze waited for; `runs/fr6/`
  in `.git/info/exclude`; C25 in the tracker and the decisions log (2026-12-19).
- The vCPU quota. On 2026-12-23 it's 96 G and VT vCPUs in us-east-1 and 32 in us-east-2, so at most 32 g6e.xlarge at
  once over every project here. The 36 runs go in waves. A run that meets VcpuLimitExceeded stays unlaunched, and the
  next `--submit` (after every earlier instance has ended) takes it. That next `--submit` at the same commit sends
  the same ClientToken for each subnet. AWS's idempotency page (Amazon EC2 developer guide, "Ensuring idempotency in
  Amazon EC2 API requests", read 2026-12-18) describes a replay only for a request that completed successfully, and
  its retry table says to retry server errors, which is where InsufficientInstanceCapacity sits. The fakes can't show
  what EC2 does with a token whose earlier call failed, so the first real retry should be watched.
- Done: the freeze (contract 8), on 2026-12-23. The author was asked "should I lock FR-6's plan now, or do you want to
  go through those five choices first?", with the commit, the public timestamp and the push to the private repository
  named, and answered: "Yes, lock it". That's no yes to a launch.
- The `caller_root` question (contract 10, A1), which names the 37 runs and the cost.
- `--status` between waves: no wave goes until every earlier run has final hours, and the hours come from there.

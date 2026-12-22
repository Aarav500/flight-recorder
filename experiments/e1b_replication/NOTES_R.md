# Lane R notes: the powered E1b replication (block 3)

Built under `experiments/PAID_BUILD_1218_CONTRACT.md`. Section numbers below are the contract's. Nothing here has
launched, spent or read a run file. PRESPEC.md is a draft: its first line is `DRAFT, NOT FROZEN` and its pins are
zeros until the freeze (contract 8).

## What's here

- `e1b_repl_job.py`: the job copy of `scripts/e1b_job.py` at 6b73e22 (2.2 to 2.4). Its `UV` is E1b's template plus
  the four rider blocks; `render()` with no riders gives E1b's render byte for byte, and `bake()` refuses a stage and
  components mismatch and any uncommitted byte.
- `e1b_repl_registry.py`: the registry copy (4.1 to 4.3), with the Smoke and Primary ceilings and the caps 530
  GPU-hours and USD 980.
- `launch_repl_aws.py`: the launcher copy (3.1 to 3.5, 6), with FR-1's caller check and redaction.
- `diffcheck.py`: the statement-level diff of the three copies against E1b's bytes at 6b73e22 (4.4).
- `analyze_repl.py`: the registered analysis (7.1, 7.4). It imports e1b_primary's functions and never runs it.
- `exact_tests.py`: the pinned copy of C13's two exact tests (C13's rule: "Keep Newcombe deciding, go ahead").
- `PRESPEC.md`, `approvals.json` (section 6's text, both empty cells left empty), `DEVIATIONS.md` (empty).
- `tests/`: Lane R's tests. There's no `test_integration_*` file here.

## How the tests run

Every test works in a scratch clone made with `git clone --shared --no-checkout` into a pytest temp folder, with only
the paths it needs checked out there. Commits happen only inside those clones. The repository is only read. The
clone's copy of `scripts/launch_e1b_aws.py` gets a fake bucket (`fr-deploy-000000000000`), so no real account id
reaches any test output. AWS is a fake `aws` first on PATH (`tests/fake_aws.py`), with no credentials or config.

Files of other lanes come from the working tree when they exist. When one is missing the clone gets a synthetic
stand-in (`tests/standins.py`). On 2026-12-18 the stand-ins in use are `riders/hq_prompts.json`,
`probe/pa_pairs.json` and `riders/PRESPEC.md`; Lane D's `rider_bundle.py`, `host.py`, `hq.py`, the probe lane's
`pa.py` and Lane T's `trl_facts.py` were present and used as they are.

The analysis fixtures are built by e1b_primary's own synthetic run generator, renamed to the replication's ids and
seeds, and every fixture file carries `synthetic_fixture`. The planted-signal fixture is 99 v 99, the smallest that
clears the 98-run floor. E1b's results file is never read in a test: the clone gets a synthetic one with invented
counts.

`e1b_primary` is imported only after `tests/static_check.py` finds no top-level side effect in it or in any
repository module it imports (contract 9.3). None of analyze_b, j3_addendum, write_pins_b, verify_pins_b or _cli is
called.

A second clone is frozen the way section 8 describes (pins filled, DRAFT line gone, PRESPEC.sha256, a well-formed
fake receipt, REGISTERED.json). There the dry run refuses only for D15, a smoke leg submits against the fake once
caller_root is filled in that clone, and the registered analysis passes its freeze check and stops at the missing
launches.json.

The import trace (`tests/test_import_trace.py`) found these repository files in the fixture analysis: the lane's
analyze_repl.py and exact_tests.py with the job and registry copies, e1b_primary and its closure (e1_primary, e1_event, e1_detectors,
e1b_labels, e1b_offline_gate, e1b_registry), anticipatory/curvature_detectors.py, benchmark/harness.py and
score_prime.py, five flightrecorder files and the four paper/analysis files. All are pinned. The pins also hold
e1_supplementary.py and two event candidates, which e1b_primary loads only in its self-test and sensitivity rows.
They're frozen E1 files, so pinning them costs nothing.

The whole suite takes 8 to 20 minutes, depending on what else the machine runs. Most of it is the 99 v 99 fixture.

## Delegated choices

Each of these is the assistant's, on the author's instruction. He hasn't read the final text and can veto any of them.

- Run ids `e1brep_<arm>_<task>_s<seed>`, with `_leg_a`, `_leg_b` and `_leg_c` for the smoke legs. Instance tags
  `fr-e1brep-<stage>-<k>`, project tag `flight-recorder-e1b-repl`.
- The copies find the repository root from their own path, and each puts only the folders it needs on sys.path.
- The launcher redacts every line it prints (a module-level print), as FR-1's main() does for messages.
- Manifest names are relative to the stage folder (3.5).
- DEVIATIONS.md takes commit rows in a ```commit-deviation fence and pin rows in a ```pins-deviation fence.
- E1b's `--rerun` is gone. A rerun of a smoke leg needs the author's words and a deviation row (10 item 10).
- On a failed planted control the withheld output goes to `out/repl_sealed_k<k>.json`.
- E1b's H-audit and its reporting rows RR2 to RR5 aren't run. The replication's questions are H1 and H2.
- The pooled rows with E1b give counts and rates only, with no test and no interval.
- `--control-draws` is accepted in fixture mode only.
- The job copy carries extra `E1B_*` constants naming E1b's registered template, package tree, lock and gate.
- `main()` of the job copy passes the stage's riders to `bake()`.
- Launching stops only at the cap, the replacement limit, the spend ceiling or the end of the seed supply. Unlaunched
  main runs that the spend room still holds block the analysis until they're launched.
- A fixture analysis waits for 1.5 GB free physical and 2.5 GB free virtual memory (the test-suite floor), while the
  registered analysis waits for 3 GB and 3.5 GB (must-rule 5).
- PRESPEC.md has a second block, ```pins-untracked, for the four `paper/analysis/` files the analysis imports. paper/
  is ignored and never committed. The analysis checks them against the working tree and refuses if one is committed
  at HEAD; the launcher doesn't read that block. This follows K-judge's rule D29.
- `experiments/c13_resolution_digest/d2_power.py` isn't pinned. The copy in `exact_tests.py` is, with the source's
  SHA-256 at copy time in its docstring. Pinning the source would make the analysis refuse whenever C13 edits it.

## Review round 2 fixes (2026-12-18)

- R2-3: every results file now records `module_sha256` (the LF SHA-256 of each file in E1b's `RERUN_MODULES`) and
  `env` as E1b's `_analysis_env` builds it (python, numpy and scipy, plus the offline gate's interpreters). A rerun
  goes through `check_rerun`, which refuses on any change E1b's `check_rerun_b` refuses on. PRESPEC.md section 9
  says so. Tests: `test_rerun_refuses_a_changed_rerun_module_or_environment` and
  `test_check_rerun_refuses_a_k0_record_without_module_hashes`.
- R2-4: PRESPEC.md section 4 names the model for each scope-rule size. Model B's are 90 pairs for Fisher and 55 for
  Newcombe, from the design's own tables. The contract's 7.1 item 4 and the design's section 8 still carry the model
  C figures alone. Neither is this lane's file.
- R2-5: PRESPEC.md section 0 has the three missing CHOICE lines, each with its DELEGATED line, worded as contract 11
  words them. `tests/test_prespec_text.py` checks them and the section 4 wording.

## Review fixes pbfix1 (2026-12-19): contract version 2

- B1, section 4.6: g6e.xlarge only, for every stage. `--submit` takes 1 run an instance for a smoke leg, 12 for
  `main` and 14 for `main_replace`; --plan and the dry run take other values and print the would-refuse. The
  worst-case line (`worst_guard`, `RATE` 1.877111, `WORST_H` 11.25 h smoke and 1,038.75 h primary) runs at --plan,
  the dry run, --submit and each batch. A launched instance counts its final measured hours, else the larger of its
  hours so far and its backstop plus 15 minutes. A launch record of another type refuses.
- B1, section 4.7: a ClientToken per subnet (FR-1's form), one retry with the same token, then a lookup by token.
  Found counts as launched. Otherwise SystemExit, and `launch.lock` keeps its IN FLIGHT note (written and fsynced
  before each batch, reset to the pid line once the records are on disk). `release_lock` deletes only a bare lock.
  `aws_guards` scans each region for instances tagged `Project=flight-recorder-e1b-repl` in a live state and refuses
  any that no launch record names. RECORD_KEYS are unchanged.
- B1, section 6: `RATIO_ASK` 1.30. For `main` and `main_replace`, a `b_over_a_hours` above 1.30 or not a number
  refuses unless `hours_ratio_override` is filled, whether or not `neutrality_override` is.
- B2: approvals.json is the contract's section 6 block, byte for byte (five cells).
- B3: `submit_rules` passes the verdict to `rider_bundle.neutrality_problems` with the gate's pin from
  `riders/PRESPEC.md`, the gate's LF SHA-256 at the launch commit and REGISTERED's `riders_prespec_sha256`. `guards()`
  runs `riders_freeze_problems` and checks `riders/PRESPEC.md.ots` (contract 8 step 5).
- B4: PRESPEC.md section 13 pins `riders/neutrality_gate.py`, `riders/analyze_hq.py`, `riders/check_prompts.py` and
  `probe/check_pairs.py` (zero rows until the freeze). `effective_pins` takes PIN rows for them like any other pin.
- The bake runs `riders/check_prompts.py` and `probe/check_pairs.py` on the prompts and pairs as committed, before
  any rider-on job, and refuses on a FAIL (contract 8 step 1).
- PRESPEC.md: step 8 names the 1.30 ratio and the IN FLIGHT rule; step 5 names both receipts; section 12 has a
  "Version 2 launch rules" part for 4.6, 4.7 and the ratio rule.
- Tests: `tests/test_launcher_v2.py` (9.3 and 9.5(e), (f) and (h) at unit level, plus the contract lane's 4.6 and
  4.7 cases). `tests/fake_aws.py` takes `--filters`, keeps ClientToken idempotency and injects read timeouts.

### Choices in this round

- CHOICE: the IN FLIGHT note lists the batch's run ids, the token seed, each ClientToken and one read-only
  `describe-instances` line per region, then three steps: record a found instance (or confirm none), then delete the
  lock. The launcher itself never deletes a lock that holds a note.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- CHOICE: the rider data checks run once per commit per process, and only when each check script's working-tree bytes
  equal its blob at the launch commit. The data files are read from the commit, not the working tree.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- CHOICE: the riders' receipt and freeze checks sit in `guards()`, beside PRESPEC.md's own, so the dry run shows them.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- CHOICE: `submit_rules` takes an optional `riders=` dict (`gate_pin`, `gate_at_commit`, `riders_prespec_sha256`) so
  unit tests need no git read. The launcher never passes it; it reads git at the launch commit.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- CHOICE: the tag scan fails closed: a describe error in any region refuses the submit.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- CHOICE: a REGISTERED.json that names no `riders_prespec_sha256` refuses `main` and `main_replace`, beside what
  `neutrality_problems` checks.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- CHOICE: launches.json is written and fsynced before the lock is reset. A crash between the two leaves a note whose
  run ids are all recorded, and the note's step 1 says to delete the lock then.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

## Allowlist entries in diffcheck.py beyond the contract's list

- Launcher `INSTANCE_HOURS`: only its comment changed, to name `runs/e1b_repl/`. The value is still the registry's.
- The rest of the entries carry their contract section in diffcheck.py itself.

## Open items for the main session

These come from the contract's section 10 as they touch this lane, plus what the build found.

- C numbers: the replication itself is REGISTERED and has no C number. C25 is FR-6, C26 is the riders' analyses and
  C27 is P-a. Nothing in this lane's files names a C number for the replication.
- Add the exclude lines of 3.6 before any collect.
- Confirm `E1B_PACKAGE_COMMIT` (6b73e22) against E1b's main launch records and their `package_sha256`. This lane
  can't read runs/.
- The dry run against real AWS (read-only) settles the instance role's reach for `e1/e1b_repl/`. Until caller_root
  is filled it refuses a root caller, and before 2027-01-30 every --submit refuses (D15). Read the G-instance vCPU
  quota: the main queue needs 25 instances, 100 vCPUs.
- The freeze sequence of section 8. Fill both pins blocks from the LF bytes. The four paper/analysis lines stay in
  the pins-untracked block.
- If C13 changes the four copied functions before the freeze, decide whether to re-copy. `tests/test_exact_tests.py`
  fails if the functions differ and skips its SHA check, with a message, if only other parts of the file changed.
- The replication's new LOG fields need a dated addendum when its runs enter the C13 cache (10 item 8).
- Report the smoke legs' B to A hours ratio with the neutrality verdict. Above 1.30 (or not a number) the launcher
  refuses `main` and `main_replace` until the author's words fill `hours_ratio_override` (contract 6, version 2).
- An --submit that stops with an IN FLIGHT note in `runs/e1b_repl/launch.lock` is settled by the note's steps (the
  read-only lookups are the main session's) before anything else is submitted.
- The smoke group admits exactly three legs.
- No new download is needed by this lane.
- The author's items A1 to A6 are unchanged. The hq prompts and P-a pairs (A2) came in on
  2026-12-22 (riders/PRESPEC.md section 2).

## After the freeze, 2026-12-22

- The tests freeze a copy of the plan, so they need its draft. `riders/testing/draft_form.py` turns a frozen PRESPEC.md
  back into it, for `tests/conftest.py`, `riders/tests/test_d_freeze_pins.py` and FR-6's integration test. It reads the
  real plans and never writes them. No pinned file changed.
- Once DEVIATIONS.md holds a PIN row or approvals.json a filled `caller_root`, the clones need the freeze commit's
  versions of those two files. No test covers that yet.

## Notes for other lanes

- Lane D: the job copy and diffcheck call `rider_bundle.strip_riders`, `check_host_blocks`, `check_components` (which
  returns the tuple in COMPONENTS order), `build_bundle(read)`, `bundle_sha256` and `bundle_b64`, and read
  `BUNDLE_FILES` as (repository path or a falsy value, tar path). The launcher's dry run imports diffcheck and
  rider_bundle, so a broken rider_bundle refuses every launch.
- Lane T: `experiments/fr_logging_v2/trl_facts.py` is in the bundle and in the pins.
- The integration agent: `tests/conftest.py` builds clones and fixtures that the 9.5 tests may reuse. Lane R's files
  don't need any change from another lane.

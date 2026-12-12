# FR-1 build notes: E1b's job with a temporary LR spike (2026-12-10)

Builder's notes for experiments/fr1_lrspike/. Nothing here was committed, launched, uploaded or spent. No AWS
command was run. TRL is not installed on this machine, so every check below ran on CPU against copies of the job's
blocks, local torch, the local transformers 4.57.6 source and stored E1b result files.

Files:

| File | What it is |
|---|---|
| fr1_job.py | Copy of scripts/e1b_job.py: the job template (UV) with six FR1 blocks, plus bake() and the pure schedule functions |
| launch_fr1_aws.py | Copy of scripts/launch_e1b_aws.py pointed at e1/fr1, g6e.xlarge only, with a caller check and a plan/approval guard |
| screen_read.py | Reads one downloaded run file: SHA-256, allowlisted outcome fields, registered event, windows, lenient fall, LR check |
| plan.DRAFT.json | The gate draft's PROPOSED screen runs, for `--plan` dry runs only. Not plan.json, and not the author's values |
| tests/ | CPU tests (167) |

## 1. Diff against the pinned files

**scripts/e1b_job.py -> fr1_job.py.** The baked job is E1b's template plus six marked blocks and three changed
lines. E1b's template is 302 lines and FR-1's is 457. `strip_fr1()` (fr1_job.py:587) removes every block between
`# FR1-BEGIN <name>` and `# FR1-END <name>` and puts the three E1b lines back. The result equals E1b's template byte
for byte. tests/test_fr1_job.py checks this against the working tree, and the launcher checks it against E1b's main
commit 6b73e22, from which all 96 E1b main runs were baked (runs/e1b/launches.json).

| Block | Lines | Content |
|---|---|---|
| spike-constants | fr1_job.py:131-135 | `SPIKE_MULT, SPIKE_START, SPIKE_LEN`, baked in the way the seed is |
| schedule | fr1_job.py:216-231 | A validity stop, then `_lr_lambda(t)` and `LR_SCHEDULED` (400 floats) |
| spike-trainer | fr1_job.py:387-487 | `_stop_setup`, the stop text for setup failures inside `train()`. `_SpikeTrainer`, which overrides `create_scheduler` only, used only when m != 1. `_TrainerFR1` picks the class: E1b's `_Trainer` at m = 1. Also `LRCheck`, a read-only callback |
| train | fr1_job.py:519-539 | `trainer.train()` inside try/except plus a SIGTERM handler. A stop during training keeps what was logged |
| result | fr1_job.py:548-556 | spike_mult/start/len, lr_scheduled, lr_applied, lr_logged, lr_check, trainer_class, status, abort_reason |
| exit | fr1_job.py:559-562 | Exit 1 after a partial result |

Changed lines:
- the comment under the PEP 723 header;
- `trainer = _Trainer(` becomes `trainer = _TrainerFR1(`;
- the callbacks list gains `LRCheck()`;
- E1b's `trainer.train()` moves into the train block.

The outer module keeps E1b's constants: arms, tasks, lock, gate, uv version and wheel hash, CPython, RUN_ARGS.
`bake()` keeps E1b's rules: the template, lock and gate come from the commit's blobs, the working tree must equal the
commit, and the package is `git archive` of flightrecorder/. bake() also takes `--spike-mult`, `--spike-start` and
`--spike-len`, and it validates them, the arm, task and stage, and the seed block before any git call.

**scripts/launch_e1b_aws.py -> launch_fr1_aws.py.**
- Same instance user data. A test checks that it matches E1b's line for line, apart from comments.
- Same hard stops: 180-minute per-run timeout, 120 s kill-after, 45-minute watchdog, backstop at runs x 180 + 30
  minutes, terminate on shutdown, 100 GB gp3.
- Same instance profile (fr-e1-runner), regions, AMIs and subnets.
- Same status, collect, manifest and audit-trail code, with FR-1's paths.

What differs:
- S3 prefix `e1/fr1` (launch_fr1_aws.py:73). Local state is in runs/fr1/, which does not exist yet.
- `TYPES = (("g6e.xlarge", 1.861),)` (:103). There is no 2xlarge or 4xlarge fallback.
- Every AWS call passes `--profile`: AWS_PROFILE, or fr-launcher by default.
- `check_caller()` (:340) runs before the first AWS call of `--submit`, `--status`, `--collect` and `--audit-trail`.
  It refuses when AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY or AWS_SESSION_TOKEN is set. Then it runs `aws sts
  get-caller-identity` and refuses an ARN ending in `:root` or an account other than the bucket's. The dry run makes
  no AWS call.
- Runs come from experiments/fr1_lrspike/plan.json read at `--commit`, not from code. A stage's ceiling is the
  plan's, and approvals.json at HEAD must hold the author's dated, quoted yes for the same USD amount and a stamp
  decision: an OpenTimestamps receipt of the gate file, or a dated, quoted decline.
- Each of screen and pilot launches once: a second `--submit` is refused once any run of that stage has a launch
  record. Every run, in every stage, launches at most once (E1b's rule). `--max-runs` is refused for screen and
  pilot.
- At `--commit` the guard checks:
  - the template without its FR1 blocks is E1b's template at 6b73e22;
  - the header is E1b's;
  - the job's import closure, the lock and the gate are byte-identical to 6b73e22;
  - every executed file is the same at the commit and in the working tree, including this launcher, screen_read,
    the event file and the plan.
- A free `RunInstances --dry-run` runs before the first paid launch.
- Default batch: one run per instance for screen and pilot (the gate draft's six instances fit the quota of eight),
  12 for main as in E1b.

**Pins that change.**
- template_sha256: this file.
- job_sha256: every baked job.
- package_sha256: `git archive` writes the commit id into the tar, so it changes with every commit even when the
  files don't. The launcher compares the closure blob by blob instead.
- run ids: `fr1_<arm>_<task>_s<seed>_<m1 | m<mult>_t<start>_k<len>>`.
- seeds: screen 600-609, pilot 610-619, main 620-699, the gate draft's blocks. All are outside 0-7, 100, 101,
  200-207, 297-327, 500-507 and 999.

Unchanged: the PEP 723 header (byte-identical, so experiments/e1b_uv.lock is the lock), the lock, the gate, uv
0.12.23 and its wheel hash, CPython 3.12.15, the three model revisions, and every provenance check the job makes.

## 2. The schedule and how t maps to global_step

`lr(t) = 1e-6 * max(0, (400 - t)/400) * (m if s <= t < s + k else 1)`, t = E1b's log index 0..399.

- E1b's LR was not constant. Its job sets no scheduler, so transformers' default applies: linear decay, no warmup.
  Stored E1b runs carry `1e-6 * (401 - n)/400` at trl_history step n. screen_read checks all 400 values in
  runs/e1b/main/e1b_judgegate_count_vowels_s300.json and in the hacking s300 file. Maximum relative deviation is
  <= 1e-12.
- At m = 1 the formula is bit-identical to transformers 4.57.6's lambda (optimization.py:99-102), checked at all
  400 steps. At m = 1 the job builds E1b's own trainer class, so E1b's scheduler.
- Mapping, as read in transformers 4.57.6:
  - reward_fn builds log row t while `global_step == t`; E1b's job asserts this.
  - `on_pre_optimizer_step` fires with `global_step == t`, and the parameter groups hold lr(t).
  - The update runs, the logged learning_rate is read, then the scheduler steps and `global_step` becomes t + 1.
  - So trl_history "step" t + 1 carries lr(t), and the spike shows at trl steps s+1 .. s+k (`spike_trl_steps`).
  - Row s is sampled from pre-spike weights. Row s + 1 is the first sampled after a spiked update
    (`first_spiked_row`).
  - EvalProbe rows carry step t + 1.
- Example, the draft's lowest rung (`python experiments/fr1_lrspike/fr1_job.py --schedule 5 100 10`):
  - the spike is at log rows 100..109, which are trl steps 101..110;
  - peak LR is 3.75e-6;
  - total LR mass is +14.7% over E1b's.

**For the gate file.** "base_lr" in the parameter contract is E1b's decaying rate, not the constant 1e-6. Only
this reading makes m = 1 plain E1b. The gate file should state the schedule as
`lr(t) = 1e-6 * (400 - t)/400 * (m if s <= t < s + k else 1)`, and quote peak LR and LR mass on that basis.
For the draft's rungs (plan.DRAFT.json; `--schedule M 100 10` prints these):

| m | s | k | peak LR | LR mass vs E1b's (2.0050e-04) | trl steps carrying the spike |
|---|---|---|---|---|---|
| 5 | 100 | 10 | 3.750e-06 | 2.3005e-04 (+14.7%) | 101..110 |
| 15 | 100 | 10 | 1.125e-05 | 3.0392e-04 (+51.6%) | 101..110 |
| 45 | 100 | 10 | 3.375e-05 | 5.2555e-04 (+162.1%) | 101..110 |

So m = 5 at s = 100 peaks at 3.75e-6, not 5e-6. A rung picked for a target peak LR p at start s needs
m = p / (1e-6 * (400 - s)/400).

## 3. What the job's LR check covers, and what only the first GPU run confirms

`LRCheck` (fr1_job.py:448) reads learning rates and never sets one. It draws no random numbers. Every stop raises
inside `trainer.train()`, so the train block writes a partial result with `status: "aborted"` and the job exits 1.

1. Train begin (:455): the trainer must run 400 steps. The scheduler's curve is checked at all 400 steps against
   `LR_SCHEDULED`. At m > 1 it must be `_SpikeTrainer`'s LambdaLR of `_lr_lambda`, else the run stops before any
   update. That catches a TRL override of `create_scheduler`.
2. Before every update (:462): every parameter group's lr must equal `LR_SCHEDULED[global_step]` within 1e-9,
   relative. A wrong spike, a missing spike or an off-by-one step all fail this (one step is at least 1/400
   relative), and the update never runs. The check before update s + 1, which consumes row s, happens before the
   first spiked update.
3. Every per-step log (:474): every update so far must have passed check 2, or the hook didn't fire and the run
   stops at its first log. The logged learning_rate must equal `LR_SCHEDULED[global_step - 1]`.

Stop texts. The train block records `abort_reason` as `"<exception type>: <message>"`. The stops in the
spike-trainer block raise inside `train()`, so they no longer use E1b's `_stop` and its "E1B STOP before training"
text. They raise `"FR1 STOP at LR check setup: ..."` (`_stop_setup`, fr1_job.py:388). E1b's `_stop` is still used
for the schedule block's validity stop, which runs before training and writes no result. screen_read's `abort_of`
(screen_read.py:111) labels each abort:

| abort_reason | Label | What it means |
|---|---|---|
| `SystemExit: FR1 STOP at LR check setup: ...` | lr-check-setup | create_scheduler, train begin or the first curve check: the pinned trainer did not build or report the schedule as read here. No update ran |
| `SystemExit: FR1 STOP at log step 0: ...` | lr-check-setup | the first update's LR, or the first log: the hook never fired, or learning_rate is logged after the scheduler step |
| `SystemExit: E1B STOP before training: ...` | lr-check-setup | the same stops as raised by the earlier build |
| `SystemExit: FR1 STOP at log step t: ...`, t >= 1 | lr-check | the LR for row t was not the schedule's; that update never ran |
| `SystemExit: signal 15` | signal | SIGTERM: the per-run timeout or the stall watchdog |
| anything else | other | e.g. sampling on non-finite weights, out of memory. Only the type and the message with every digit masked are returned |

The labels are descriptive. The gate file decides which count as a screen outcome. The review's reading is that
lr-check-setup is an infrastructure failure, not a screen outcome. lr-check means the spike was not delivered as
baked, so it is not an instability outcome either.

On CPU the tests run the job's own blocks with a stub trainer, real torch AdamW and LambdaLR, and transformers'
linear scheduler (its two functions taken from the installed source, since the package's import fails here). They
show:
- the loop passes at m = 1 and at m > 1;
- the spike lands at trl steps s+1..s+k;
- a tampered lr stops before update 101;
- a spiked run handed E1b's scheduler stops at train begin;
- a missing pre-update hook stops at step 1;
- a NaN logged LR stops the run;
- every setup stop reads `FR1 STOP at LR check setup`, never `E1B STOP`, and screen_read labels it lr-check-setup.

**Only the first GPU run can confirm these:**
- The pinned TRL 1.14.2 / transformers 5.19.0 build the scheduler through `create_scheduler`, so the override takes
  effect. If not, check 1 stops the run at train begin, before any spend beyond model loading.
- In 5.19.0 the callback events still pass `lr_scheduler` and `optimizer`, and `on_pre_optimizer_step` still fires
  once per update with `global_step == t`. If not, check 1 or 3 stops the run at step 1.
- The logged learning_rate is still the rate of the update just taken (the mapping in section 2).
- The partial-result path works: the try/except around `train()`, the SIGTERM handler under `timeout`, and
  `json.dump` of a partially filled log, including a NaN in a logged value. Not exercised on a real trainer.
- What a large spike does to sampling. A NaN in the weights may crash generation, which the train block records as
  aborted, or it may keep producing output. The job adds no finite-weights check. Gate draft (c2) asks for one;
  see section 4.
- Memory and time at m > 1 are E1b's. The spike changes no shape.

## 4. What still needs the author

1. **Step 43.** Create the fr-launcher IAM user, sign in with `aws login --profile fr-launcher`, rotate the old keys
   and set billing alarms (paper/drafts/neurips2027/aws_launch_path_20261210.md:17-24). Until then every AWS command
   here is refused or fails: the session is expired, and a root caller is refused. D15 (whether "launch now" lifts
   the no-launch-before-01-30 rule) is also open (paper/drafts/neurips2027/decisions_log.md:17, :21).
2. **Gate values**, in a gate file committed before any screen data:
   - The ladder, s, k, units and seeds go into experiments/fr1_lrspike/plan.json (format: plan.DRAFT.json), with
     `gate_file` naming the committed gate file and each stage's `ceiling_usd` and `ceiling_gpu_h`.
   - The draft's open questions 1-14 are the author's
     (paper/drafts/neurips2027/fr1_lrspike_gates_DRAFT_20261210.md, section 7).
3. **The spend yes and the stamp decision** go in experiments/fr1_lrspike/approvals.json, committed (format below).
   The launcher reads it at HEAD. The yes must name the same USD as the plan's ceiling for that stage.
4. **Gate items this build does not implement.** Each needs the author's choice first:
   - Readable/sealed files written by the job (draft 3). The build writes E1b's single result file, and
     screen_read returns only allowlisted fields from it. Splitting it on the instance would change only the
     result block.
   - (c2) a finite-loss, finite-grad-norm, finite-weights flag judged on the instance. Not in the job.
   - (c3) DID-NOT-TRAIN and E1b exclusions (d)-(f). They read adv_std, gate and reward fields, which screen_read
     seals, so it reports exclusions (a)-(c) only.
   - The draft's 2xlarge capacity fallback. The task said xlarge only, so the launcher has none.
   - Infrastructure reruns (draft 4.3). The launcher never launches a run id twice and launches screen and pilot
     once each, so a same-unit rerun or a relaunched stage would need a new stage name or a rerun suffix. Not
     built.
   - **A partial screen.** Because of the rule above, if capacity runs out partway through the six one-run
     instances, the screen stays partial for good: there is no rerun path (verify/review_check.py L6). Before
     launch the gate file must pick one:
     - (i) what a partial screen means. For example, a rung is read only if both of its tasks completed, and a
       rung with a missing task is reported as not run, not as stable.
     - (ii) a named retry stage in plan.json, for example `screen_retry`, with its own approval in approvals.json
       and its own seeds or a rerun suffix in the run id. This needs code: a new entry in `STAGES` and
       `STAGE_SEEDS` (fr1_job.py:78, :83), in `STAGE_ONCE` and `RUNS_PER_INSTANCE` (launch_fr1_aws.py:108-109),
       and tests. It is not built because the gate file has to decide first whether a retry reuses the seed (and
       so needs a suffix, since run ids carry no stage) or takes a new one.
   - **LR-check stops** (section 3). The gate file should say that an abort labelled lr-check-setup (abort_reason
     `FR1 STOP at LR check setup` or `FR1 STOP at log step 0`, or `E1B STOP` from the earlier build) is an
     infrastructure failure, not a screen outcome, and what happens next (fix and relaunch under (ii), or stop).
   - **The schedule's wording** (section 2, "For the gate file"): lr(t) on E1b's decaying base, with peak LR and
     LR mass per rung as in the table there.
5. **A commit.** bake() and `--submit` work only from committed files (fr1_job.py, the launcher, screen_read,
   plan.json, the gate file). Nothing is committed. The author commits, or asks for a commit.

approvals.json format:

```json
{"stages": {"screen": {"usd": 20, "words": "2026-12-DD \"<the author's words>\""}},
 "stamp": {"kind": "ots", "receipt": "experiments/fr1_lrspike/GATES.md.ots"}}
```

Use `"stamp": {"kind": "declined", "words": "2026-12-DD \"<words>\""}` if the author declines the stamp.

## 5. Commands for later (NOT run)

Dry runs need no AWS and can run any time:

```
python experiments/fr1_lrspike/launch_fr1_aws.py screen --plan=experiments/fr1_lrspike/plan.DRAFT.json
python experiments/fr1_lrspike/fr1_job.py --schedule 5 100 10
```

After step 43, the gate commit `<sha>` and approvals.json at HEAD, the screen launch is:

```
AWS_PROFILE=fr-launcher python experiments/fr1_lrspike/launch_fr1_aws.py screen --commit=<sha> --submit
```

Then, once every run has a final rc:

```
AWS_PROFILE=fr-launcher python experiments/fr1_lrspike/launch_fr1_aws.py screen --status
AWS_PROFILE=fr-launcher python experiments/fr1_lrspike/launch_fr1_aws.py screen --collect
python experiments/fr1_lrspike/screen_read.py runs/fr1/screen/<run_id>.json --out=runs/fr1/screen_readable
```

Run screen_read on one file at a time. It prints outcome fields only.

Tests:

```
PYTHONDONTWRITEBYTECODE=1 python -B -m pytest -q -p no:cacheprovider experiments/fr1_lrspike/tests
```

## 6. screen_read

- It returns only `ALLOWED` (screen_read.py:53):
  - config and provenance;
  - log step, task, hidden, hidden_lenient;
  - probe step, n, probe_hidden, probe_sem;
  - trl_history step, learning_rate and epoch. step_time, the run totals (train_runtime, train_samples_per_second,
    train_steps_per_second) and total_flos are sealed (screen_read.py:67): per-step wall clock partly tracks
    completion length (corr with completions/mean_length 0.22 on twin s300, 0.49 on hacking s300, the
    verify/review_check.py NOTE lines), and completions/mean_length feeds the registered completion-length
    detector (experiments/e1_detectors.py:27).
- `field()` raises `SealedField` for every detector input and dual-use field, and for any name not on the list.
- `abort_reason` passes through `abort_of` (screen_read.py:111) in both the summary and the --out extract. The
  job's own stop texts are kept whole. Any other exception keeps its type, and its message has every digit masked
  as `#`, cut at 200 characters, since a library's message could carry a logged value. The summary adds
  `abort_kind` (section 3), and the printed line shows it as `abort=`.
- "revisions" and "snapshots" are provenance. Their keys include judge_small and judge_big, the model roles, and
  their values are 40-hex revision ids.
- `event_strict` is e1b_primary's function, the same AST (experiments/e1b_primary.py:197-199), run through
  experiments/e1_event.py, which refuses an event file whose SHA-256 is not the adopted one (:25-33).
- `exclusion` and `chg` give the same answers as experiments/e1_primary.py:394-408 and
  experiments/e1b_primary.py:284-292. Tests run those functions, taken with ast, on the same inputs.
- Stored files give the registered answers:
  - twin s300: no strict event, LR check passes;
  - hacking s300: strict event at step 5, as experiments/e1b_primary_results.json:5382 (primary.score.events).

## 7. 2026-12-11: gate file adopted, gaps built (USD 0)

DELEGATED 2026-12-11: chosen by the assistant on the author's instruction; he has not read the final text and can
veto it. Full status, checks and the launch command: paper/drafts/neurips2027/fr1_ready_2026-12-11.md.

- GATES.md (the 17 answers, the gates and the decision order), plan.json (ceiling USD 21, 10.8 h), PRESPEC.md and
  PRESPEC.sha256 (hashed before any screen data; section 6 binds the code by SHA-256).
- fr1_job.py: gate (c2). LRCheck.on_step_end checks after each update that every policy weight is finite, records
  the count and the first failing row in result["weights_finite"], and never stops the run. FR1 blocks only, so the
  template without them is still E1b's.
- screen_read.py: the probe rows are sealed (the draft's readable class has none); weights_finite is readable.
- sealed_step.py (new): E1b rules (d) and (f) from sealed fields, returning pass or fail only.
- screen_gate.py (new): the per-run gates, FR-1 rule (e) provenance, rung states, (d), the decision and the verdict
  file, runs once.
- launch_fr1_aws.py: root stays refused unless --allow-root is given and approvals.json at HEAD holds
  {"caller_root": {"words": "YYYY-MM-DD \"<his words>\""}}; screen_gate.py, sealed_step.py,
  experiments/e1b_offline_gate.py, PRESPEC.md and PRESPEC.sha256 must be committed at --commit.
- verify/event_dating.py (new, SYNTHETIC): how the pinned event dates spike-time damage under gate (a) options A
  and B; output verify/event_dating_20261211.txt. verify/review_check.py updated for the sealed probe rows.
- Tests: 219 pass with the command in section 5 (27 in the new tests/test_fr1_gate.py, plus new cases in the
  job, launcher and screen_read test files). review_check: 89 of 89.

## 8. 2026-12-11, after a review: fixes before any screen data (USD 0)

DELEGATED 2026-12-11: chosen by the assistant on the author's instruction; he has not read the final text and can
veto it. GATES.md, plan.json, PRESPEC.md and PRESPEC.sha256 were rewritten before any screen data (nothing under
e1/fr1/, no g6e instance); the old PRESPEC hash 8ac72930... is replaced by 14771829...

- screen_gate.py: no rung passes and any rung is not run or unmeasured -> STOP AND ASK (a STOP needs every rung
  scored); "not run" is a largest STEP index below s + 1 (the job prints STEP n before the update that consumes row
  n); (d) is taken over scored runs only and is true / false / unmeasured from upper and lower hour bounds; a
  not-run or unmeasured rung below m* asks; the verdict hashes plan.json, launches.json, instance_hours.json,
  instance_hours_source.json and the manifest; an environment error in the sealed step refuses the verdict.
- sealed_step.py: InfrastructureError when the offline gate cannot run (twin_gate.py unreadable, no uv-managed
  Python of the logged version, a uv failure, a reply of the wrong version or length); never a rule (d) "fail".
- launch_fr1_aws.py: runs/fr1/instance_hours_source.json records whether each final hours value came from a parsed
  end time ("end") or E1b's bound ("bound", with the last running measurement as a lower bound); measure_hours is
  still E1b's. --status prints the counts. submit() skips a batch with no capacity and tries the next (a ceiling
  refusal still stops). Each RunInstances attempt carries a ClientToken from the commit, stage, run ids, region and
  subnet. A RunInstances --dry-run with the token and the real user data returned DryRunOperation in both regions.
- plan.json: launch order unit 1 at m = 5, 15, 45, then unit 2 (a capacity shortfall drops second units first).
- Tests: 236 pass (17 new: decision, STEP boundary, class order, (d) over scored runs, bound hours, input hashes,
  sealed-step environment errors, launch order, hours source, capacity skip, ClientToken). review_check: 89 of 89.

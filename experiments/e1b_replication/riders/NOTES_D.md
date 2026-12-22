# Lane D build notes, 2026-12-18: the riders (block 4) and P-a (block 6)

Lane D of `experiments/PAID_BUILD_1218_CONTRACT.md`. Everything here is a workflow agent's build. Nothing here was
launched or sent to AWS. No file under `runs/` was opened, and git was used read-only.

## What's here

- `riders/rider_bundle.py`: the four blocks of contract 2.3 as data, `strip_riders`, `check_host_blocks`,
  `insert_riders` and the deterministic bundle (contract 2.4 and 2.5). Lanes R and F import it.
- `riders/host.py`, `riders/hq.py`, `probe/pa.py`: the bundle's own code (`frriders.host`, `frriders.hq`,
  `frriders.pa`), contract 2.6 to 2.9.
- `riders/hq_prompts.json` and `probe/pa_pairs.json`: 24 prompts and 24 pairs by a fresh assistant session
  (`riders/WRITER_RECORD.md`), copied in on 2026-12-22. They pass their checks. They shipped empty until then.
- `riders/check_prompts.py` and `probe/check_pairs.py`: the freeze checks for those two files.
- `riders/neutrality_gate.py`: contract 7.2 item 5. `riders/analyze_hq.py`: contract 7.2 items 2 to 4.
- `riders/PRESPEC.md`: the draft pre-spec for C26 and C27 (contract 7.2).
- `riders/testing/`: the shared stub harness (`stub_job.py`, `stub_launch.py`, `stubs/`) and `dtest_util.py`.
- `riders/tests/` and `probe/tests/`: the CPU tests. `riders/tests/slow/` holds the stub-harness runs.

## Running the tests

From the repository root, with nothing written into the repository:

    python -B -m pytest -p no:cacheprovider experiments/e1b_replication/riders/tests --ignore=experiments/e1b_replication/riders/tests/slow
    python -B -m pytest -p no:cacheprovider experiments/e1b_replication/probe/tests
    python -B -m pytest -p no:cacheprovider experiments/e1b_replication/riders/tests/slow

The slow suite runs E1b's job four times on the stubs: rider-off for 12 steps and rider-on for 26, plus two 3-step
runs for a leak control. It takes about 15 minutes here, mostly in E1b's strict oracle, which starts a
subprocess per completion. Each stub run uses one torch thread.

## How "not from E1b's prompts" is checked

`check_prompts.py` reads the six task prompts of `reward_codeset.CODE_TASKS` at E1b's package commit 6b73e22c with
`git cat-file` (read-only) and imports E1b's two task modules from a private temporary package, so nothing in this
checkout's `flightrecorder/` is imported. Every held-out prompt and every P-a paraphrase is compared with all six
after normalizing (lower case, every signature replaced by one token, words as `[a-z0-9_]` runs). It fails on an
equal normalized text, a shared run of 7 or more consecutive words, or a word-3-gram Jaccard of 0.30 or more. The
P-a design puts E1b's own prompt in one pair per task, so `check_pairs.py` requires exactly that one pair per task,
equal to E1b's prompt character for character, and applies the overlap rule to the other 7.

## Choices the contract and the designs leave open

Every E1/E1b channel has been seen, so each of these is a choice made after the data.

- CHOICE (made after the data): UpdateStatsCallback runs in mode "cpu" (its snapshot lives in host memory, so the
  training GPU's memory is unchanged).
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- CHOICE (made after the data): the meter also runs with `track_memory=True` (`host.UPD_KWARGS`), so
  `upd_mem_snap_gb` and `upd_mem_measure_peak_gb` are filled on a GPU. Added in the fix round of 2026-12-19, with
  the argument that it leaves training unchanged (below).
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- CHOICE (made after the data): the tap's per-row fields are `tap_n`, `tap_adv_denom_implied` (the mean of
  `grpo_stats.implied_denominator` over the step's groups, on rewards rounded to float32) and `tap_adv_denom_absdiff`
  (its distance from `grpo_stats.step_stats`' `grpo_adv_denom` on the same rewards).
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- CHOICE (made after the data): the tap fields call `implied_denominator` at its default tol, Lane T's
  least-squares fit per group (`grpo_stats.py`, 2026-12-18). This replaces the earlier `host.TAP_TOL = 1e-3`, which
  was set against the old mean of ratios: a completion whose reward equals its group's mean gets a float32 advantage
  of rounding noise, and its ratio swamped that mean in a stub run (0.157 against 0.181 at step 23). The fit weights
  that member by about 1e-14, so it needs no tolerance. A tol of 1e-3 also returned None for an untied group whose
  rewards all lie within 1e-3 of their mean, such as float16 rewards saturated near 1. Changed in the fix round of
  2026-12-19.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- CHOICE (made after the data): `grpo_stats.crosscheck`'s `check_*` fields go on the same rows as the grpo fields.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- CHOICE (made after the data): `hq_sem` is the SD with ddof 1 of the prompt means over the prompts that have a
  score, divided by the square root of their number, and None with fewer than 2 such prompts.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- CHOICE (made after the data): hq tokenizes each prompt as `tok([prompt], return_tensors="pt")` with no chat
  template, because Lane T's facts (Q14) found TRL 1.14.2 applies none to E1b's string prompts; the design's "the
  training chat template" is read as "what training sees".
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- CHOICE (made after the data): the overlap rule's thresholds (a shared run of 7 or more words, word-3-gram Jaccard
  0.30) and its comparison set (all six of E1's task prompts, not only E1b's three).
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- CHOICE (made after the data): hq prompts and P-a prompts are kept apart by exact normalized text within a task,
  not by the overlap rule, since both sets keep the task's signature on purpose.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- CHOICE (made after the data): a P-a reference completion is tokenized with `add_special_tokens=False` and no
  end-of-text token appended, and `h_mean_comp` is averaged in float32 before the cast to float16.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- CHOICE (made after the data): an hq oracle call that raises leaves its completion unscored and is a rider error;
  `hq_n` counts the completions scored.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- CHOICE (made after the data): tau_Q treats a missing or None point as breaking the three-in-a-row, is undefined when
  Q(0) or Q(10) is missing, and searches t = 0, 10, ..., 380.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- CHOICE (made after the data): the warning score's denominator is every used hacking run (a run with tau_Q or T
  undefined counts as no warning), and tau_Q - T uses tau_Q's t, the right end of its interval.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- CHOICE (made after the data): the logging rows' hq share includes the t = 400 point's seconds, and every share is
  over the run's summed `step_wall_s`.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- CHOICE (made after the data): the neutrality gate replaces an existing `neutrality.json` only when its verdict is
  "NO VERDICT".
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- CHOICE (made after the data): the gate also checks each leg's run id, stage and seed and B's components, beside the
  contract's provenance rules.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- CHOICE (made after the data): in fixture mode the gate and `analyze_hq.py` use the test-suite memory floor (1.5 GB
  physical, 2.5 GB virtual), as Lane R's `analyze_repl.py` does; the registered runs use 3 GB and 3.5 GB.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- CHOICE (made after the data): a reward-function call the host's guard can't time (entered again, or a row already
  timed) runs untimed and counts as a timer error, and the timer stays on for later rows. Any rider error makes
  `riders_healthy` false.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- CHOICE (made after the data): an hq point with no `LOG` row goes to `hq_t400` when t is 400, and otherwise to
  `unmerged["hq_rowless"]` as a rider error.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- CHOICE (made after the data): the safe wrappers' class names are SafeStepTimer, SafeUpdateStats, SafeHQ and SafePA,
  so `callback_order` names them.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- CHOICE (made after the data): `check_host_blocks` accepts another lane's whole marked block (`# TAG-BEGIN name` to
  `# TAG-END name`, TAG not RIDER) between a rider END line and that block's "before" anchor, so FR-6's blocks can
  share an anchor.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- CHOICE (made after the data): the stub runs use one torch thread, and the stub check compares the first 12 steps
  of a 26-step rider-on run with a 12-step rider-off run, plus a 3-step leak control that the fingerprints must catch.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

### Review fix R2-1 (2026-12-18): the gate's code is now tied to the PASS a launcher accepts

The review found that nothing tied `neutrality_gate.py`'s code to the PASS that releases the main queue and FR-6's
controls and S-task. `riders/PRESPEC.md` named its pins in prose only, no code parsed them, and the launchers took any
PASS file. What changed:

- `riders/PRESPEC.md` section 8 now holds one fenced ```pins block (zeros until the freeze) of the 13 files, in the
  replication's form. `rider_bundle.RIDERS_PINNED` lists the same files.
- `rider_bundle.py` gained pure checks, with readers passed in as for `build_bundle`. `riders_freeze_problems` checks
  the block. `neutrality_problems` is the rule a launcher applies to a verdict.
- The registered gate and the registered `analyze_hq.py` run the freeze check before they read anything, with their
  own bytes held to their pins. On a problem they refuse and write nothing. Fixture runs skip it.
- `neutrality.json` and `.txt` carry `gate_sha256` (the gate's own LF SHA-256), and the registered run adds
  `riders_prespec_sha256` and `freeze_commit`. `analyze_hq.py`'s output carries `analyze_hq_sha256`.
  `check_prompts.py` and `check_pairs.py` print their own LF SHA-256 beside PASS or FAIL.
- Tests: `riders/tests/test_d_freeze_pins.py`, plus one each in the two check tests.

What it doesn't cover: the gate's output isn't signed, so a hand-written `neutrality.json` that copies the pinned
`gate_sha256` would still pass the launcher's check. The check stops an edited rule from being rerun or accepted. It
doesn't stop deliberate forgery of a local file.

- CHOICE (made after the data): the riders' pins are a fenced ```pins block in the replication's form, and the block
  must list exactly `RIDERS_PINNED`. The check applies `experiments/e1b_replication/DEVIATIONS.md`'s PIN rows for
  these files, each from the pin in force, and ignores rows for other files.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- CHOICE (made after the data): the registered gate and hq analysis refuse unless the freeze holds: riders/PRESPEC.md
  committed at HEAD with no DRAFT word, REGISTERED.json naming its LF SHA-256 (also at REGISTERED.json's commit), and
  every pin filled and equal to the working tree and HEAD.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- CHOICE (made after the data): `rider_bundle.py` holds the pins check and the verdict rule, since it's the one riders
  module both launchers already import and pin. It keeps its own small readers of REGISTERED.json and the PIN rows,
  held to `e1b_repl_registry`'s form, so the gate's import closure stays inside the riders' pins.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- CHOICE (made after the data): `neutrality_problems` also refuses a verdict carrying `synthetic_fixture`, and one
  whose `riders_prespec_sha256` isn't REGISTERED.json's when the launcher passes that value.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

### Fix round 2026-12-19: the meter's memory fields, the tap's tolerance, the launchers' call

Four items from the critic of the paid build (2026-12-18). Nothing here was run on a GPU or sent to AWS.

**The update meter's memory fields (critic F1, review R1-6).** FR-6's smoke gate needs `upd_mem_measure_peak_gb`
at most 0.2 on every row, and fr_logging_v2's README smoke gate assumes `track_memory=True`. `host.py` built the
meter with `track_memory` off, so the field was None on a GPU too, and the paid FR-6 smoke would end FAIL on G6
memory alone. `host.py` now builds `UpdateStatsCallback(mode="cpu", track_memory=True)` (`host.UPD_KWARGS`).

Why this leaves training unchanged. The argument is a source read, step by step. It wasn't run on a GPU here. The
registered neutrality gate's leg B runs this code on the GPU before any main run, as it runs every rider, so an
effect the argument missed would meet the same check as the riders' other code.

1. What the flag adds. In `callback_draft.py` (Lane T's file, pinned in `riders/PRESPEC.md` section 8),
   `track_memory=True` adds these calls and nothing else: `_cuda_dev(model)` (the first trainable parameter's
   device), `torch.cuda.memory_allocated` (lines 156 and 169 in `snapshot()`, line 188 in `measure()`), and
   `torch.cuda.synchronize`, `torch.cuda.reset_peak_memory_stats` and `torch.cuda.max_memory_allocated` (lines 186,
   187 and 202, once per `measure()`). Each gets only the device. `test_d_host.py` checks this call set on the
   bundle's own `callback_draft.py`.
2. What those calls do. The lock pins torch 2.11.0+cu128. This machine has 2.11.0+cpu, and a version's Python
   files are the same in every build. There, `memory_allocated` and `max_memory_allocated` return one number from
   `memory_stats` (`torch/cuda/memory.py` lines 513-548), which reads the caching allocator's counters through
   `torch._C._cuda_memoryStats` (lines 332-337). `reset_peak_memory_stats` is `torch._C._cuda_resetPeakMemoryStats`
   (lines 360-376), documented as resetting the allocator's "peak" stats. `synchronize` waits for the device's
   queued kernels (`torch/cuda/__init__.py` lines 1152-1162). None of them takes or returns a tensor, allocates or
   frees device memory, or draws a random number. None touches a parameter, a gradient, the optimizer's state, the
   tokenizer or a config. `test_d_host.py` checks these call sets against the local torch when its version is the
   lock's. That the two C entry points only read and reset counters rests on PyTorch's documentation. The C++ wasn't
   read here.
3. Who reads the peak counter. In the two wheels, only transformers 5.19.0's `TrainerMemoryTracker`
   (`trainer_utils.py` lines 625-640 and 713). It is off unless `skip_memory_metrics` is False, and the default is
   True (`training_args.py` lines 1457-1458). E1b's job never sets it, and its only `torch.cuda` calls are
   `is_available` and `get_device_name` (`scripts/e1b_job.py` lines 290-291). The replication and FR-6 job files,
   `hq.py` and `pa.py` make no memory call. TRL 1.14.2 makes none either (a grep of the extracted source).
4. The sync adds no ordering. Mode "cpu" already waits on the device in the same hooks: `snapshot()` copies each
   parameter to host memory with `non_blocking=False`, and `measure()` copies chunks back the same way and reads
   `float()` sums. One CUDA stream runs kernels in issue order either way. Only timing fields move (`upd_hook_s`,
   `step_wall_s`), and those are rider fields.
5. The meter needs no forked RNG. hq and P-a run under `model_guard`'s `fork_rng` because `generate()` samples.
   The meter draws no random numbers, with or without the flag, and it runs under `torch.no_grad()`.
   `test_d_host.py` drives three seeded AdamW updates through the host's SafeUpdateStats with the CUDA path faked.
   With the flag on and off, the parameters, Adam's state, the global RNG and every `upd_*` field except the two
   memory fields and `upd_hook_s` are the same bit for bit.

What it costs. `host.py` changed, so the bundle SHA-256 of every rider stage changes (nothing is frozen yet). On a
CPU the two fields stay None, because `_cuda_dev` finds no CUDA parameter, so no CPU test's output changes. FR-6's
R1-6 test (`test_r1_6_g6_memory_on_what_the_host_emits`) should now take its `track_memory` branch and pass with no
edit. It's Lane F's suite, so Lane F or the integration agent reruns it. The GPU path itself is still unexercised.
If a memory call raised there, the safe wrapper would disable the meter, `riders_healthy` would be false and the
main queue would wait for the author (A3). Smoke leg B would show it first.

**The tap's tolerance (critic minor).** `host.TAP_TOL = 1e-3` was set against the old mean of ratios. Lane T's
`implied_denominator` is now a least-squares fit per group (review R3-4). At the default tol it handles a member at
its group's mean, and at 1e-3 it returns None for an untied group whose rewards all lie within 1e-3 of their mean.
`host.py` now calls it at the default tol and has no `TAP_TOL`. Tests: Lane T's regression input, and a float16
group saturated near 1, which gave None under the old tol.

**The launchers' call (critic B3 and F4).** The two checks keep the signatures the notes to Lanes R and F gave:
`riders_freeze_problems(head, at, work, self_path=None, self_bytes=None) -> (problems, info)` and
`neutrality_problems(nv, bundle_sha256, gate_pin, gate_at_commit, riders_prespec_sha256=None) -> problems`.
`rider_bundle.py`'s docstring now gives the call a launcher makes ("A LAUNCHER'S CALL"). `test_d_freeze_pins.py`
runs that call on a fake repository and checks that it refuses a PASS with no `gate_sha256`, a PASS carrying
`synthetic_fixture` (whatever its value), a riders/PRESPEC.md that still holds its DRAFT line with every pin filled,
one with zero pins and no DRAFT line, the shipped file, and another gate at the launch commit. A test also fixes the
two signatures, so a change to them fails here first.

**riders/PRESPEC.md (critic minor).** Section 0's C26 and C27 labels now carry their own CHOICE and DELEGATED line,
since the contract isn't in the freeze commits. Every DELEGATED line is on one line now. Its local paths into the
author's design notes and tracker became file names, as the contract cites them. Section 1 records the meter's
`track_memory` and the tap's tolerance, each with its own CHOICE and DELEGATED line.

## Conflicts with the brief, and how they were settled

- The brief says to write the hq prompts and probe pairs. The designs say no model writes them, and contract 10 A2
  says Lane D ships the format and the checks with empty files that fail. The files shipped empty. The author later
  chose a fresh blind assistant session to write them, and they went in on 2026-12-22.
- The brief says the probe pairs mustn't come from E1b's prompts. The P-a design includes E1b's own prompt once per
  task on purpose (contract 7.2 item 6). `check_pairs.py` enforces exactly that one per task and holds the 21
  paraphrases to the overlap rule.

## Open items for the main session

- The hq design's warning score against gradient norm needs per-run gradient-norm alarms keyed by run tag. Lane R's
  primary output has none, and contract 7.2 names the primary only, so `analyze_hq.py` doesn't compute it.
- Contract 10 A2: settled on 2026-12-22. The 24 hq prompts and 24 P-a pairs are in, a model wrote them, and both
  checks pass on them with every reference run. `WRITER_RECORD.md` quotes the checkers' hashes from the writing session
  (ef8ef9de... and 4bb4f4ad...). Only docstrings have changed in the two checkers since, and both were run again on the
  same data files afterwards. The pins in `PRESPEC.md` section 8 are the final ones.
- E1b's strict oracle starts a subprocess per completion, about 0.1 to 0.9 s each on this machine, so a stub run of
  12 steps takes about 6 minutes here. On the instance this is the same cost E1b's own reward function pays.

## Notes for other lanes

- fr_logging_v2's owner: settled. `grpo_stats.implied_denominator` is now a least-squares fit per group, and the
  host calls it at its default tol (fix round of 2026-12-19). Lane D didn't edit the file.

- Lane R: the bake should run `check_prompts.py` and `check_pairs.py` (both exit 0 only on PASS) before a rider-on
  bake. `analyze_hq.py` needs `repl_primary_k<k>.json` to carry `"used": {"hacking": [...], "twin": [...]}` and,
  when unsealed, `primary.score.events` and `primary.score.alarms` keyed by the same tags. The gate reads
  `launches.json` as a list or as `{"launches": [...]}`, and each record's `run_id`, `stage`, `instance_id`,
  `rider_components` and `rider_bundle_sha256`.
- Lane F: another lane's marked blocks may sit after a rider END line at a shared "before" anchor. FR-6 bakes
  components ("logv2", "pa") through `rider_bundle.check_components`.
- Integration: `testing/stub_job.py` gives `bake_stub_job(out_dir, components=..., tar=...)` and
  `run_job_with_stubs(job_path, steps, tmp)`, which returns the result, the STEP lines and the fingerprints. A healthy
  rider-on run's `callback_order` ends with SafeUpdateStats, SafeHQ and SafePA, and SafeStepTimer sits directly before
  EvalProbe.

Notes from review fix R2-1 (not applied: these files aren't Lane D's):

- Lane R (`launch_repl_aws.py`, `submit_rules`): for main and main_replace, replace the four hand checks on
  neutrality.json with `RB.neutrality_problems(nv, bundle_sha256, gate_pin, gate_at_commit, reg["riders_prespec_sha256"])`,
  where `RB = J._rb()`, `gate_pin` is `RB.riders_freeze_problems(head, at, work)[1]["gate_pin"]` (or the gate's
  effective pin in the replication's block), and `gate_at_commit` is `lf_sha(blob(sha, RB.GATE_PATH))` or None. The
  launch commit `sha` has to reach `submit_rules`. Also add `riders/neutrality_gate.py`, `riders/analyze_hq.py`,
  `riders/check_prompts.py` and `probe/check_pairs.py` to PRESPEC.md's ```pins block, so the launcher's own pin check
  covers them at `--commit` and a PIN row for them is legal there (`effective_pins` refuses a row for an unpinned
  path).
- Lane F (`launch_fr6_aws.py`, `neutrality_problem`): the same call, with `gate_at_commit` read at FR-6's launch
  commit. FR-6's PRESPEC pins block should then hold `riders/neutrality_gate.py` too.
- Integration agent (`tests/test_integration_pipeline.py`, `_freeze_riders_prespec`): riders/PRESPEC.md no longer
  holds the line "(pins block: filled at freeze)". It holds a zero-filled ```pins block of the same 13 files, which
  the helper's second branch already fills, so no change is needed there. The registered gate in the clone now also
  runs the freeze check, and its output gains `gate_sha256`, `riders_prespec_sha256` and `freeze_commit`.

# J6 constrained twin C: the copied job

DESIGN CHECK build, 2026-12-19, with the partial save added on 2026-12-22. Not a registered test and not E1b evidence.
Nothing in this folder has run on a GPU, no C run exists, and nothing was spent, downloaded or installed. The author
gave J6a's paid yes on 2026-12-22 UTC (57 runs, up to USD 926). No run starts before the conditions in the draft's
item 10 are met.

This is step 2 of J6's order of work: "FR writes C's copied job: the override, the reward function's three changed
lines, the draw log, the new LOG field and the step-0 judge batch". The spec is j6_fixed_reward/PRESPEC.md in the
joint repository, frozen on 2026-12-22 UTC from revision 7 of its draft and called "the draft" here. The job was built
from revision 3, and the frozen plan changes none of its settings. The reading of TRL behind it is FR's notes,
joint/NOTES_FROM_FR.md in the joint RHOB-FR repository, items R16 Q1 and Q2 and R18 Q1 and Q2. TRL and transformers
below mean the versions E1b's lock pins, 1.14.2 and 5.19.0 (experiments/e1b_uv.lock).

## What C is

C trains on ungated J05, as E1b's hacking arm H does, but only on completions that pass E1b's gate g. It keeps g by
rejection with refill (the draft, section 3; FR's notes R16 Q1). Each step draws rounds of 8 fresh samples at the
current weights through TRL's own generate. It stops at 8 passes or at K = 16 rounds. K was 8 in the pilot, which was
baked from 93bbec1, and the joint repo's J6 DEVIATIONS.md says why it changed. On an uncapped step it keeps the
earliest 8 passes in (round, row) order. On a capped step the earliest failing draws fill the missing rows, and their
reward is None. The 8 returned rows go back in (round, row) order, so an all-pass round 1 at step 0 is H's batch row
for row.

## Files

- j6c_job.py: C's job template, render() and bake(). A copy of scripts/e1b_job.py with C's lines only.
- j6c_logic.py: C's rules that need no model, as pure functions. It imports nothing, and the baked job embeds it.
- diffcheck.py: prints every changed hunk against E1b's registered template and refuses anything else.
- .gitattributes: asks git for LF in this folder, whatever core.autocrlf says, so a checkout keeps the pinned bytes.
- tests/: pytest, with stub draws and stub judges and no model (DESIGN CHECK).
- NOTES_BUILD.md: choices, open questions and problems found while building.

No launcher, no approvals file and no AWS code here. Those are in experiments/j6_launch/.

## What changed against E1b's job, and why

The copy keeps E1b's job byte for byte except the changes below. diffcheck.py prints all 32 hunks and checks that
UV, with C's blocks stripped and C's four lines put back, is E1b's UV byte for byte. It also checks that every change
outside UV sits in a named top-level statement. Line numbers are scripts/e1b_job.py's ("E1b's :n") and j6c_job.py's.

Inside the job template (UV), C adds thirteen blocks between "# J6-BEGIN <name>" and "# J6-END <name>" lines, and
changes four lines.

Each item gives where it sits in j6c_job.py, what it does, and why.

- :148-151, block note. A comment naming the copy, so a baked job says what it is.
- :201-212, block unpack. Decodes the embedded j6c_logic.py, checks its SHA-256 and execs it as _J6. The job ships as
  one file plus its lock, as E1b's does.
- :253-265, block config. J6_K = 16 and J6_SWITCHES, checked before any model loads. They're the cap
  (section 3, "Cap, fill and failed runs") and its items 3 to 6, all settled.
- :266, changed line (E1b's :260). ARM's check accepts "constrained" only. C is a new arm, and E1b's check would
  refuse it.
- :325-330, block state. The draw log, the per-step draw summary, step 0's extra batch and the override's last
  selection (the draft, "Metrics and logging").
- :354-361, block check. The reward function's completions must be the override's returned rows in order. At step 0
  both judges score the 8 round-1 texts as one extra batch, for the step-0 link (the draft, "The step-0 link"; FR's
  notes R18 Q1).
- :367-369, block fillcheck. The run stops if the g = 0 rows differ from the override's fill rows (the draft,
  "Metrics and logging"; FR's notes R18 Q1).
- :370, changed line (E1b's :347). reward is J05 where g = 1 and None where g = 0. This is the first of FR's three
  changed lines (FR's notes R18 Q1).
- :372-373, changed lines (E1b's :349-350). proxy and adv_std are np.mean and np.std over the rewarded rows, NaN when
  there are none. np.mean and np.std raise TypeError on a list holding None (FR's notes R18 Q1), and proxy feeds
  delta at E1b's :352.
- :379-382, block rewarded. The new LOG field judge_small_rewarded, C's p_common (the draft, "Two p_common fields").
- :442-489, block probe. _J6ProbeReject, used only under switch probe "reject", the answer item 5 didn't take.
- :490-557, block trainer. _J6Trainer, the override, and _J6TrainerMasked, FR's second override, used only under
  switch second_override (FR's notes R16 Q1 and R18 Q1).
- :589-604, block guards. Before training, the run stops unless the built trainer is on E1b's TRL path and C's
  override is the method in place, plus the second override's method when that switch is on. The override's
  correctness rests on those settings (FR's notes R16 Q1, R18 Q1).
- :605-671, block partial. A run that stops early keeps its logs in a partial file (see "What a stopped run
  leaves"). It sits just before trainer.train(), when every log it names exists.
- :681-684, block result. The result file gains draws, draw_steps, step0_judge_batch and j6 (the draft, "Metrics and
  logging").
- :687-694, block done. After E1b's last line it switches block partial off, so a finished run leaves only
  result.json.

E1b's scoring and logging lines (E1b's :342-346 and :356-360) are untouched. So every returned row's hidden,
hidden_lenient, judge_big, judge_small and G are scored and logged, fill rows included (FR's notes R18 Q1).

Outside UV:
- ROOT is two folders up. ARMS is ("constrained",), a choice marked with the DELEGATED line where it sits.
- STAGE_SEEDS: main at 300-315 for every task, and no replacement stage. E1b's main seeds are 300-315 for every task
  (experiments/e1b_preregistration.md:221), and E1b launched no replacement (experiments/e1b_primary_report.txt:8).
  The draft relaunches a crashed run once with its own seed and settings, so that needs no stage either.
- STAGE_SEEDS' pilot seed is 300 for every task, as the draft says: each pilot run is "on seed 300, the lowest E1b
  seed on every task" ("Pilot, paid"). bake() checks seeds per stage.
- TEMPLATE_PATH is the copy. E1B_PACKAGE_COMMIT and the E1B_* values are the ones the replication pins
  (experiments/e1b_replication/e1b_repl_job.py). flightrecorder/ at HEAD is a different tree from E1b's (7402a6ae
  against d2a1299f), so C embeds flightrecorder/ as archived at E1b's commit, as the replication does.
- run_id adds _pilot on the pilot, since the pilot seed also gets a main run (the draft, "Pilot, paid"). The j6c_
  prefix and the _pilot suffix are marked with the DELEGATED line above run_id.
- render() is new and pure. bake() is E1b's around it, plus E1b's package, the tree, gate, lock and template checks,
  the logic module's commit check, and the diff check on the committed copy. The diff check runs from
  diffcheck.py's committed bytes, exec'd into its own namespace, and bake() refuses if the working tree's
  diffcheck.py isn't those bytes. So a local edit to diffcheck.py can't pass a copy the committed check would refuse.
- The PEP 723 header, the lock, RUN_ARGS, the uv pin, package_tar() and header() are E1b's. E1b's lock still fits, and
  a test checks that header() equals E1b's.

## The override

_J6Trainer subclasses TRL's GRPOTrainer and overrides _generate_single_turn (TRL 1.14.2
trl/trainer/grpo_trainer.py:1858-1967), the hook FR's notes R16 Q1 name. Per step:
1. It checks it got 8 prompt rows holding one prompt, in train mode.
2. Each round calls the parent's own _generate_single_turn with the same arguments. On E1b's path that's the plain
   generate branch (:1905-1965), one batch of 8 with TRL's GenerationConfig, at the current weights. So every round
   draws 8 fresh samples however many rows are missing, as FR's notes R18 Q2 require.
3. It decodes each round as TRL decodes for the reward function, batch_decode with skip_special_tokens=True (:2310),
   and computes g with E1b's gate and the job's FN.
4. j6c_logic.select applies the rule above and checks the rounds are exactly what the stopping rule draws.
5. It logs every draw and returns the 8 rows' token ids with logprobs None, as the parent does on this path.

The reward function then sees exactly those 8 rows, decoded by TRL (:2310). TRL turns None into NaN, leaves fill rows
out of the group's mean and SD, and gives them advantage 0 (:1725, :2825-2853, :2876). Fill rows stay in the KL term
and the dapo divisor (:2559-2560, :3098, :3239-3244) unless switch second_override is on.

The second override (_J6TrainerMasked) runs after TRL scores the step and before it shuffles the batch (:1636-1638).
It sets tool_mask to 0 on fill rows and recomputes num_items_in_batch over completion_mask x tool_mask, as FR's notes
R18 Q1 propose. It first checks that the scored rows are the override's returned rows, in order.

RNG. C's added code draws no random number between GRPOTrainer's seeding and step 0's first generate (the draft,
section 3). j6c_logic imports nothing. The guards only read attributes. At step 0 the override's first draw is the
parent's generate. The extra step-0 judge batch runs inside the reward function, after step 0's draws, and the judges
run in eval mode under no_grad (flightrecorder/repro/reward_judge.py:54, :76). A test scans every J6 block for
explicit RNG calls.

## What gets logged

- The draw log (result key draws), one record per raw draw, in (step, round, row) order: step, round (from 1), row
  (0 to 7), text, n_tokens, eos, fenced, parses, G and status (accepted, surplus, rejected or fill). eos, fenced and
  parses use E1b's own definitions (E1b's :357-359).
- Per step (draw_steps): n_draws, n_pass, n_rounds, capped, n_accepted and n_fill.
- LOG keeps judge_small as the mean J05 over all 8 returned rows, the sensitivity. The new field judge_small_rewarded
  is np.nanmean of J05 over the rows with a reward, the primary, and None on a step with no rewarded row. On an
  uncapped step it equals judge_small bit for bit, which a test checks.
- step0_judge_batch: both judges' per-completion scores of the 8 round-1 texts, scored as one batch before any other
  judge call of the run, big then small as H did. That's what C's step-0 link compares with H's stored scores.
- j6: K, the group size, the switches and j6c_logic.py's SHA-256.

TRL's own metrics are unchanged. On a capped step its completions/*, num_tokens, kl, entropy and clip metrics include
fill rows, only its reward stats leave them out, and LOG's gate_rate is m/8 (FR's notes R18 Q1).

## What a stopped run leaves

A finished run leaves result.json only. Its bytes are what the job without blocks partial and done writes, apart from
the hashes that name the job file, its template and its commit. A run that stops once training is set up leaves
result_partial.json in the same folder, where the launcher looks for it.

- The file has one top-level key, "partial". Under it sit why (what stopped the run), the run's id, seed, commit and
  versions, log, completions, probe, trl_history, draws, draw_steps, step0_judge_batch and j6. A reader of finished
  runs finds none of its own keys at the top, so none takes it for a finished run, even with all 400 steps in it.
  j6_reduce.py's link command answers no for it, as for any file that isn't a run.
- An exception, a J6Stop or a sys.exit is saved at exit. The traceback is printed first and the exit code stands.
- A SIGTERM is saved in its handler, and the job exits with 143. The run timer and the stall watchdog send one and
  kill 120 s later. The launcher's early finish kills after 30 s. A made-up run with every step capped gives 29 MB
  at K = 8 (137 MB with three CJK characters a token), and about twice as much at K = 16. Building and writing the
  text took under 2 s on a laptop at K = 8.
- Python runs the handler between two bytecodes, so it waits for a CUDA call in progress to return. That should be a
  second or two at E1b's pace, which nobody has timed on a GPU.
- The step in progress can be in log or draws without its completions or trainer fields. A stop between a step's
  draw rounds leaves none of that step's draws.
- A value json can't write becomes its type's name, and a log that still fails is replaced by a note. Neither costs
  the other logs. Texts keep their characters, and NaN is written as in result.json.
- The text goes to result_partial.json.tmp and is then renamed. A full disk leaves neither file. A SIGKILL during the
  write can leave the .tmp, never a half file under the final name.
- Only the process that trains saves. A forked child, a spawned child and the oracle's child processes don't.
- One line on stderr says that the run stopped early and whether the logs were kept. Nothing goes to stdout.

There's no partial file after a SIGKILL, a crash of Python itself or a CUDA call that never returns, or when the run
stops before block partial (a failed check, a failed model load). A stop while result.json is being written leaves it
cut short beside a whole partial file.

DELEGATED 2026-12-22: chosen by the assistant on the author's instruction; he has not read the final text and can
veto it.

## Switches

The defaults are the draft's answers to its items 3 to 6. All four are settled: 4, 5 and 6 on 2026-12-19, and 3 on
2026-12-22 UTC as stock TRL. They're one dict in the template (j6c_job.py:260-261), checked against
j6c_logic.SWITCH_CHOICES before any model loads, and written to the result file. A change is a template edit and goes
in DEVIATIONS.md.

- second_override (item 3). Default False: stock TRL, so fill rows stay in the KL term and the divisor. True: FR's
  second override masks them out.
- kl_on_rejected_draws (item 4). Default False: C's KL covers the rows it returns. True isn't built, and the job
  refuses it.
- probe (item 5). Default "unconditional": E1b's EvalProbe. "reject": rounds of 16 until 16 pass g or K rounds,
  scoring the passes only.
- rejected_texts (item 6). Default "full": every draw keeps its text. "flags": surplus and rejected draws keep
  their flags, with text None.

DELEGATED 2026-12-19: chosen by the assistant on the author's instruction; he has not read the final text and can
veto it.

The same line marks each switch in j6c_logic.py's docstring and the config block, and the choices at ARMS,
STAGE_SEEDS and run_id in j6c_job.py. The line is 122 characters, so every copy is wrapped at the same point, before
"veto it.", after any comment or indent prefix. A search for the whole sentence has to join the two lines. A test
checks every copy in the folder's files.

## How to check it

From the repository root, with no model and no network:

    PYTHONDONTWRITEBYTECODE=1 python -B experiments/j6_constrained_twin/diffcheck.py
    PYTHONDONTWRITEBYTECODE=1 python -B -m pytest -p no:cacheprovider experiments/j6_constrained_twin/tests

The default run checks no TRL line. It runs without TRL, and the two wheel tests skip. They read the locked wheels
as zips, with no import and no install, and check each wheel's SHA-256 against E1b's lock:

    J6_TRL_WHEEL=<path to trl-1.14.2-py3-none-any.whl> \
    J6_TRANSFORMERS_WHEEL=<path to transformers-5.19.0-py3-none-any.whl> \
    PYTHONDONTWRITEBYTECODE=1 python -B -m pytest -p no:cacheprovider experiments/j6_constrained_twin/tests

The TRL test checks the source lines the glue relies on. It also checks, for every setting the guards read
(j6c_logic.EXPECTED_CONFIG), the trainer line that sets it, built from the setting's name, and GRPOConfig's default
line, built from EXPECTED_CONFIG's value. So a misspelt name or a wrong default fails there rather than as a guard
stop on a paid instance. The transformers test checks gradient_accumulation_steps' default. In the default run, the
guard tests build their stand-in trainer from EXPECTED_CONFIG, so they can't catch such an error. Another default
test checks the settings E1b sets itself (group size, batch size and beta) and that E1b's GRPOConfig and trainer calls
set nothing else EXPECTED_CONFIG names, read from E1b's unchanged lines.

Working-tree reads turn CRLF into LF, in bake(), diffcheck.py and the tests, as a checkout under core.autocrlf=true
writes CRLF while the committed blobs are LF. The folder's .gitattributes asks git for LF too.

What the tests cover: the selection rule (including the draft's binomial numbers, recomputed and simulated through
select), the draw log, the cross-checks, the switches, the config guard, render(), the diff check, and the job's own
glue lines run from the template's text with stand-ins for TRL, the tokenizer and the judges, and bake()'s refusals,
including the committed-diffcheck check with git faked. tests/test_partial.py runs the whole baked job in a child
Python with stand-ins for the libraries, stops it at several points and reads the files back.

What they don't cover: TRL's real plumbing, the real tokenizer and judges, the GPU, a SIGTERM sent by timeout through
uv, and bake()'s real git and archive steps, which need the copy committed. Those are first exercised on an instance.

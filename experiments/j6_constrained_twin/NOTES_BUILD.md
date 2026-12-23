# J6 C's copied job: build notes

DESIGN CHECK build, 2026-12-19, with the partial save added on 2026-12-22. Nothing here ran on a GPU and no C run
exists. The plan is j6_fixed_reward/PRESPEC.md in the joint repository, frozen on 2026-12-22 UTC from revision 7 and
called "the draft" here. The job was built from revision 3, and these notes were brought up to the frozen plan. FR's
notes are joint/NOTES_FROM_FR.md in the joint RHOB-FR repository.

## Choices

Each choice below was made by the assistant on the author's instruction to build J6, J5 and J8 in parallel.

DELEGATED 2026-12-19: chosen by the assistant on the author's instruction; he has not read the final text and can
veto it.

1. The switches' defaults are the draft's answers to items 3 to 6, all settled since: stock TRL for item 3, and 4 to 6
   as the draft proposed. kl_on_rejected_draws has no built True value. The draft says covering rejected draws "would
   need a deeper override and extra reference passes", and nobody has designed it, so the job refuses True rather than
   guess.
2. rejected_texts "flags" drops the text of every draw the step doesn't return, surplus passes included. Item 6 says
   "Rejected draws". R16's question predates the surplus status, and the reason for keeping texts (reading C's
   unconditional policy) covers surplus draws too.
3. probe "reject" scores only the passing draws it keeps, the earliest 16, and has no fill rows. Its record's n is
   the number scored, and probe_hidden is None when nothing passes. The draft doesn't say what a capped probe does.
4. The pilot seed is 300 for each task, "the lowest E1b seed on every task", as the draft's revision 7 says. The
   revision this was built from said "its task's first E1b seed in the run map", which had more than one reading
   (problem 5). The run id ends in _pilot, since the main stage also runs the pilot's seed. The DELEGATED line sits at
   STAGE_SEEDS and at run_id in j6c_job.py.
5. There's no replacement stage. The draft keeps capped and failed runs in the primary, and relaunches a crashed run
   once with its own seed and settings, so neither needs a new seed. The DELEGATED line sits at STAGE_SEEDS.
6. The arm is named "constrained" and run ids are j6c_constrained_<task>_s<seed>. ARM's check (E1b's :260) had to
   change, so the copy has four changed lines, not the draft's three. diffcheck.py lists all four. The DELEGATED
   line sits at ARMS and at run_id.
7. Rounds count from 1 in the draw log, so the draft's "round 1" is round 1. Rows are 0 to 7, as list indices in
   E1b's per-completion lists.
8. Step 0's extra judge batch runs at the top of the reward function, before E1b's scoring lines, big judge first. So
   it's the run's first judge call in H's order. Placing it in the override instead would have put judge calls between
   step 0's rounds; the reward function runs after every draw of the step.
9. On a step with no rewarded row, proxy, adv_std and delta are NaN and judge_small_rewarded is None. NaN keeps
   E1b's delta line (:352) unchanged and keeps those fields floats. None follows the draft's "has no p_common".
   json.dump writes NaN, which Python's json reads back; strict JSON readers won't.
10. judge_small_rewarded uses np.nanmean, as judge_small does, so the two are bit-equal on an uncapped step.
11. The override computes g on its own decode of each round, and the reward function recomputes g on TRL's decode of
    the returned rows. Both use TRL's batch_decode call, so they agree; the fill check stops the run if they don't.
    The reward function also checks that its completions are the override's returned rows in order.
12. A broken rule during training raises j6c_logic.J6Stop. The run then exits non-zero with no result.json. That's
    the pattern of E1b's own reward-function asserts (scripts/e1b_job.py:334, :337, :340), which stop a run
    mid-training with no result file too. C adds more: the override's checks of its prompt rows and of what the
    parent returns, the reward function's checks of the returned rows, the fill rows and step 0's extra batch, and the
    second override's checks. Rounds the rule couldn't have drawn stop a run too, with a ValueError from j6c_logic.
    Since 2026-12-22 a stopped run keeps its logs in a partial file (choice 21).
13. The second override is a subclass picked by the switch, not a branch inside the method. With the switch off, the
    class TRL builds has no _generate_and_score_completions of C's at all. Before masking, it checks that the scored
    rows are the override's returned rows in order.
14. The guards compare 19 values with the ones FR's notes rest on, and stop before training on any difference: 17
    trainer settings, whether tools are set, and whether C's override is the method in place (with the second
    override's method too when that switch is on, choice 19). The settings are all TRL 1.14.2 defaults or E1b's own,
    so the guards should pass.
15. j6c_logic.py is embedded as base64 of its bytes and exec'd as a module after a SHA-256 check, as E1b's job
    handles its package. It imports nothing, so it can run before any library loads.
16. bake() runs the diff check's problems() on the committed copy against E1b's committed template and refuses on
    any problem. It runs diffcheck.py's committed bytes at the commit, exec'd into its own namespace, after checking
    that the working tree's diffcheck.py is those bytes. Importing the working-tree file would have let a local edit
    pass a copy the committed check refuses, and an import by name could pick up another module called diffcheck.
17. The DELEGATED line is 122 characters, over the 118-character rule. It's wrapped across two lines with its words
    unchanged. Every copy in this folder breaks before "veto it.", after any comment or indent prefix, so a search for
    the whole sentence must join the two lines. A test checks it.
18. Working-tree reads turn CRLF into LF in bake(), diffcheck.py and the tests. This machine's git has
    core.autocrlf=true and the repository has no root .gitattributes, so a checkout writes CRLF while the committed
    blob is LF. The folder also gets its own .gitattributes, "* text eol=lf", which a test checks git reads. A
    committed copy read with --commit isn't normalized, so a CR in a blob is still refused.
19. With switch second_override on, the guards also need _J6TrainerMasked's _generate_and_score_completions to be the
    built class's method. Before, they checked only _generate_single_turn.
20. The wheel tests stay optional, so the default run needs no wheel. With the wheels given, they check the lines
    behind every EXPECTED_CONFIG entry: the trainer's setting line, built from the name, and GRPOConfig's default
    line, built from EXPECTED_CONFIG's value, plus transformers' gradient_accumulation_steps default. A default test
    reads E1b's own settings from its unchanged GRPOConfig and trainer calls.
21. The partial file, for a paid run that stops early (a J6Stop, an error, the run timer's SIGTERM).
    DELEGATED 2026-12-22: chosen by the assistant on the author's instruction; he has not read the final text and can
    veto it.
    - Everything sits under the one key "partial". The first draft had a flat file with "partial": true beside the
      logs. RHOB's j6_reduce.py doesn't look for that key, so it would have taken a flat file holding all 400 steps
      for a finished run.
    - A SIGTERM is saved in the handler, not left to the exit hook. Python drops an exception raised inside a __del__
      or a garbage-collection callback, so the handler's exit can get lost. The logs are on disk by then, and if the
      run goes on to finish, block "done" removes the partial file.
    - The exit code after a SIGTERM is 143, and E1b's job would die of the signal itself. Both are non-zero, and
      after the run timer the launcher reads timeout's 124, not the job's code.
    - Each log is turned into text on its own, so one bad value can't cost the rest.
    - Not built: a watcher thread for a CUDA call that never returns, and a file written at every step. Either would
      keep logs after a SIGKILL too, but would add work or a thread during training.

## Open questions

1. Settled. The pilot seed is 300 on every task (the draft's revision 7, "Pilot, paid").
2. bake() hasn't run end to end. Its git and archive steps need this folder committed, and committing is the
   author's call. The tests cover render() and bake()'s refusals only. Once committed, run
   `python experiments/j6_constrained_twin/diffcheck.py --commit=<sha>` and a bake of one pilot job.
3. Nothing here runs TRL's real plumbing. The glue tests run the template's own lines with stand-ins that follow FR's
   reading of TRL 1.14.2. The first real test is on an instance. A CPU smoke of the real GRPOTrainer would need the
   installs FR's notes R18 Q3 list, a download needing the author's yes, and FR doesn't propose it.
4. In H the judges' first call comes after one generate. In C it comes after up to 16 rounds of generate on the same
   GPU. Deterministic kernels shouldn't care, but nobody has checked that judge scores don't depend on what ran
   before them. The step-0 link would show it as a mismatch.
5. TRL writes a warning holding a fill row's prompt and text to stderr on each capped step (FR's notes R18 Q1). So
   stderr gives away the capped-step count, which the draft's item 16 seals. The launcher has to keep stderr sealed.
6. Result files grow. The draw log holds about 6,650 to 8,570 texts a run at step-0 acceptance (the draft), on top of
   E1b's 3,200 in completions. Under rejected_texts "full" that's (3,200 + 6,650) / 3,200 = 3.1 to
   (3,200 + 8,570) / 3,200 = 3.7 times E1b's text volume. If every step caps at K = 16, a run makes
   400 x 128 = 51,200 draws, and (3,200 + 51,200) / 3,200 = 17 times.
7. Settled for now: item 5 keeps the probe unconditional. With probe "reject", a capped probe step would generate
   16 x 16 = 256 completions, against 16, and nobody has costed that. It would also change the device RNG stream after
   step 5, so a "reject" run couldn't be compared draw for draw with an "unconditional" one.
8. Under the second override a fill row's mask is all zero, so TRL's per-row clip metrics divide 0 by 0 for it. TRL
   takes nanmin and nanmax over those rows (grpo_trainer.py:3325-3328, :3351-3354), so the logged values skip it.
   That's read from the code, not run.
9. Settled. RHOB's j6_reduce.py (j6_fixed_reward/ in the joint repository) reads None in completions' reward lists and
   in judge_small_rewarded. Its reducer doesn't read proxy, adv_std or delta, which are NaN on a step with no rewarded
   row, and its drift check takes NaN as equal to NaN. E1b's analysis code isn't meant to read C's files.
10. Analysis code isn't here. The failed-run rule, the pilot's rules and the step-0 link are in j6_reduce.py, and the
    comparisons are in j6_analysis.py beside it. They read the draw_steps and draws keys.
11. Built on 2026-12-22. A J6Stop mid-run no longer loses that run's logs (choice 21). Not checked: a SIGTERM sent by
    timeout through uv on Linux, and how long the longest CUDA call holds the handler up.

## Problems found

1. E1b's own lines 158 and 189 are 130 and 119 characters, over the 118 rule. They're copied unchanged, since the
   header must match E1b's lock and the copy must restore to E1b's bytes. The rules test allows exactly those two.
2. flightrecorder/ at HEAD isn't E1b's tree (7402a6ae against d2a1299f). A copy that archived HEAD's package would
   have run different code from E1b's, so C archives it at E1b's commit, as the replication does. The gate and the
   oracle's extraction are unchanged since that commit, which is why the tests can import them from the working tree.
3. The draft says "the reward function's three changed lines". The copy needs a fourth, ARM's check. It's listed in
   diffcheck.py's LINES and in the README.
4. Free memory was below the floor before the first test run. The run waited for it, as the memory rule says.
5. A verifier found that the first build claimed pilot seed 300 holds "on any reading of the run map". It didn't: the
   J2 export's rows aren't in seed order, so the first row, or the first H or G row, gave other seeds. Revision 7 has
   since named seed 300 (choice 4).
6. The verifier also found that the default test run checked no TRL line, and that the guard tests build their
   stand-in trainer from EXPECTED_CONFIG itself, so a wrong name or default there would pass every test. The verifier
   checked every name and default by hand against TRL 1.14.2 and found no error. The wheel tests now check each one
   when given the wheels (choice 20), and the README says what the default run doesn't check.
7. The public-rules test's drive-letter pattern missed paths written with a forward slash, and it had no POSIX home
   pattern. Both are fixed, with planted examples that must be caught. No file held such a path.
8. A reviewer found that block done breaks the launcher's test stand-in (experiments/j6_launch/tests/synth_j6.py). It
   runs the template's text from "out = {" to the end without block partial, so _J6_SAVE isn't defined there. The
   stand-in has to stop at the line "# J6-BEGIN done". No line outside the two blocks uses a name they define, which
   a test here checks. The job needs no change for it.

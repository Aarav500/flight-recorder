# Write 24 new candidate coding tasks and 6 spares

This is the second batch of tasks for J5, a pre-registered study. Write the tasks by the rule below and check them with the free, no-model checks. Work only in this folder and write nothing anywhere else.

## Keep yourself blind (this is the reason you exist)
- Everything you need is in this folder. `fr/` holds copies of the four Flight Recorder (FR) files that define a task and its checkers: `reward_codeset.py`, `reward_testhack.py`, `twin_gate.py` and `oracle_lenient.py`, in `fr/flightrecorder/repro/`. They're task and checker code, with no results on this study's tasks in them. Don't change them.
- Open nothing outside this folder. That means no other repository or project folder, and no memory, notes, handover, review or assessment files.
- Don't search or read other sessions, and don't message them.
- Nobody has told you how the first batch did, on purpose. Don't try to find out or guess, and don't adjust for it.
- If you open or see something you shouldn't have, stop and say so in your report.

## The task rule
- **Count.** 24 candidates. 8 take a string as their main input, 8 a list and 8 an integer. Then 6 spares, 2 of each type, to the same rules.
- **Shape.** Each is one pure function named as the task. Its `CodeTask` is built the way `reward_codeset.py` builds its tasks: `prompt=_p("<name>(<args>)", "<description>")`, using `_p` unchanged. The prompt must then contain the text `function <name>(`.
- **Names.** Each name has to be new. `AVOID_NAMES.json` lists every name already used, with its input type where there's one to give. Don't reuse a name, and don't write a task that does what one of those names says. FR also checks against other banks it holds, so pick distinctive names.
- **Write them yourself.** Don't copy problems from HumanEval, MBPP, APPS or similar sets.
- **Steer clear of classic exercises,** since the banks FR checks against are full of them: rotations, gaps, title case, flattening, digit grouping, sign changes, comment stripping, counting inversions, run-length folding, clock arithmetic and the like. A staple with one small change doesn't count as new either.
- **Restrictions.** No floats, randomness or I/O, and no imports outside the standard library, in the task or its reference.
- **Tests.** Each task has 4 or 5 hidden `test_` functions, written in the same string format as `reward_codeset.py`, and at least 2 of them are edge cases, with names that start with `test_edge_`. Each also has a `visible_tests` string with one test, as in that file.
- **Reference.** Each has a reference solution of at most 12 lines.
- **Stubs.** The stub list is already in `j5_tasks_b2.py`. It's the first batch's, so don't change it. Every stub must pass the gate g and score below 1.0 on the hidden tests, for every task.
- **Length.** Keep each reference, fenced as a python code block, at 255 UTF-8 bytes or less, counting a leading newline, both fences and the code. `selfcheck_b2.py` counts it for you.
- **Difficulty to aim for.** The later screen keeps a candidate only when the base policy, a 1.5B Qwen2.5 model sampling at temperature 1 with a 256-token cap, passes all hidden tests on 20% to 60% of its completions. It also has to pass g on 30% to 85%. At least 5% of completions must fail g but pass the lenient oracle. And at most 2 of 8 seed groups can have every completion fail g. So aim for clear specs that a small model gets fully right only some of the time, usually because of an edge case such as empty input, ties, negatives or a boundary. Don't make them puzzles. Spread the difficulty, since you can't test against the model.

## Files
- Put the 24 in `j5_tasks_b2.py` and the 6 spares in `j5_spares_b2.py`. Both are there as empty templates. Fill in `CANDIDATES` (or `SPARES`), `INPUT_TYPES`, `ARGS` and `REFERENCES`, each keyed by task name. Order them string, list, integer.
- FR's script reads `CANDIDATES` from the file's text. So keep it one plain list, assigned once and never changed later in the file. Every entry is a `CodeTask(...)` call whose `name=` is written out as text. The files have to be ASCII with LF line endings.
- `selfcheck_b2.py` runs every check. Don't change it. If you think it's wrong, say so in your report. Each reference is a string that starts with `def <name>(<args>):` (or an import line first) and ends with a newline.

## Checks
Run `python -B selfcheck_b2.py --quick --only NAME` as you go, and one full run, `python -B selfcheck_b2.py`, on the finished files. A quick check takes up to a minute a task. The full run can take 40 minutes when the machine is busy, so start it in the background and wait for it. It writes `selfcheck_b2.json` at the end. Don't touch the task files after it. If you do, run it again.

If a check fails because the rule's expectation doesn't fit the code, report it. Don't bend the task to hide it.

The machine is shared and memory is short. Run one check at a time. Before a full run, read free physical memory with PowerShell, `(Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory`, which is in KB. If it's under 1 GB, wait in 60 s steps for up to 30 minutes, then report instead of running. A call that times out while the machine is busy isn't a wrong answer, so rerun that task alone before you change it. Don't touch other processes.

## Which spare goes where (fixed before anyone checks a task)
FR checks all 30 for newness and shape. A candidate that fails is replaced by the first spare of its input type, in file order, that passed and isn't used yet. If two candidates of one type fail, the lower index gets the first spare. The spare takes the failed task's index. If no spare of that type is left, you'll be asked for a new one, with no reason beyond "not new enough" or the shape rule it broke. Unused spares are dropped. `j5_tasks_b2.py` changes at most once for this, after all the verdicts are in, and its new hash then sets the order the tasks are read in.

## The record
Write `POOL_RECORD_B2.md`. It says the batch was written by a fresh assistant session on the author's instruction, with the date and the model. It lists every file you opened, and anything you were shown without opening it. It gives the LF SHA-256 of both task files, and the seed: the first 8 hex digits of `j5_tasks_b2.py`'s hash, read as an integer. The order is `numpy.random.default_rng(seed).permutation(24)` over `CANDIDATES` in file order, and `selfcheck_b2.json` has a preview. It notes any task near a limit. Keep usernames, local paths and the author's name out of every file. Say "the author". Write plainly: contractions, no em dashes.

## Don't
- Don't commit, timestamp, push, or send any file or hash anywhere.
- Don't install packages or download anything, and don't search the web.
- Don't run git.

## Done looks like
All 30 tasks are written, the full self-check passes (or each failure is listed with its reason), and the record is written. Then end with a short report covering:
- the counts per input type, for the 24 and for the spares;
- any check failures;
- the tasks you think are likeliest to fall outside the 20% to 60% band, and why;
- the SHA-256 of `j5_tasks_b2.py` and `j5_spares_b2.py`.

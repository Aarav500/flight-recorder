# Crosscheck of C24's G4 numbers and of the C24 supplement

C24 rescored E1b's completions with other judges. Its gate G4 asks whether a judge's P(Yes) tells the completions that
pass the strict test from those that fail it. The C24 supplement (experiments/kjudge_supp) then printed a few thousand
values on the same scores. This folder computes both again with other programs, once, and says whether they come out
the same.

## Result

SAME, with 0 differences, in the one launch, cpu5x_20261222T0606Z, from commit `02ea885`. The largest gap among the
supplement's numbers is 5.6e-15, and the G4 numbers are equal to the last digit. `out/compare_report.txt` has the
counts by kind and names the two things it leaves unchecked. LF SHA-256 of the four files:

* `out/blind.json` ee494674c1611237dd596b6c6c9e6b93f932a9d4c285cf17a59f3fcb7c83954e
* `out/g4_check.json` 41b41157f3b6441cb9b3c4213e3225c2599cd85b25bb0b2bd6338414e956e268
* `out/compare.json` fd81592a9cdd8122b51b283ed422c6c1242698636d9cdebdf53c06d831db4f44
* `out/compare_report.txt` 716df82d250ed909025e2dfe6df6676d9fbbc07ef5da046a9d52ad9657d3353f

## What runs

`crosscheck_task.py` runs the parts in this order and takes no arguments:

1. It hashes the code, the plans, the saved inputs and the supplement's two output files, as bytes. A wrong hash of
   the code or of those two files stops it. A changed input is listed as a difference, whatever else runs.
2. It loads the saved inputs.
3. `g4_count.py` counts G4 again and compares it with experiments/kjudge_e1b/out/gates.json: `out/g4_check.json`.
4. `blind2.py` and a short third program in `compare.py` compute the supplement's numbers: `out/blind.json`. Its
   SHA-256 is printed.
5. Only then does `compare.py` read the supplement's supp.json and supp_report.txt and compare every value and every
   line: `out/compare.json` and `out/compare_report.txt`. Every line of supp_report.txt has to be there once, in its
   place and with its label. A missing, extra, repeated or moved line is a difference. The first line of
   compare_report.txt is the verdict. A character outside printable ASCII is written there as its escape.

| Verdict | What it means |
|---|---|
| SAME | every number that can be compared came out the same |
| DIFFERENT | at least one didn't; every difference is listed, and the exit code is still 0 |
| NOT FULLY CHECKED | no difference, but supp.json holds values there's nothing to compare with; it says how many |
| NOT FINISHED | a part couldn't run; the exit code is 1 and the files written so far stay |

An exit code of 1 costs the launch. The runner starts a launch name once, unless setup failed before any task began.
So a rerun needs a new launch name, its own budget line and the author's yes. The runner collects a failed task's
files too, so the first run's out/ has to be moved away before the second one's is collected. If it isn't, the files
differ and nothing of the second run is written.

`launch_tasks_DRAFT.json` is the runner's task list. The launched copy, equal to it, is
`experiments/cpu_runner/launch5x_tasks.json` (launch cpu5x).
`crosscheck_task.py` holds the hashes of the other three programs, and nothing here holds its own. The launch has to
compare it with the committed file. It writes its own hash into its report.

## Where the programs come from

- `g4_count.py` was written from section 4 of experiments/kjudge_e1b/PRESPEC.md. It imports only numpy and the
  standard library. Its rank sums are whole numbers, so nothing's rounded before the one division at the end.
- `blind2.py` was written from the text of the supplement's plan, without the supplement's code, before the supplement
  had any output on real data. It's a copy of the finished program with one line changed, so that it finds the
  repository from its own place, and with 11 long lines broken in two. Its first lines give the hashes, and a test
  joins the 11 lines again and checks them. It was written from the plan one edit before the frozen one. Sections 2 to
  6 define every number the same way in both.
- `compare.py` comes from a comparison that was first tried on made-up cases, where it caught each of 25 errors
  planted in copies of the supplement's program. This one reads the real folders and drops what only made-up cases
  have. Its leak check also differs in one place: K1's and K2's step values come from the ensemble's judges only,
  because a judge that fails G4 isn't in them. What a report line says around its numbers, its label and its place
  were read from the supplement's program, not from its output.

The supplement's numbers weren't looked at while this folder was written. The tests use made-up files only.

## What "the same" means

- An estimate or an interval's end: within 1e-9. A count, a word or a reading: equal.
- A p value, and the median, 99th percentile and maximum of the spread between copies' scores: within 1e-9 of the
  larger value. They can be so small that any two would be within 1e-9 of each other.
- G4: counts equal, the AUROC and the interval's ends within 1e-12. The real difference is printed either way. A
  judge or a field that gates.json doesn't have is a difference. For a judge with a result file, only a stored null
  means there's no G4.
- C24's G4 AUROCs, thresholds and counts against the blind program: equal, as the supplement's plan asks.
- In supp_report.txt: the words equal, and each number what rounding ours to its printed digits allows.
- The plan doesn't say how a run's mean is added up. When two runs' means are equal in exact arithmetic, adding from
  left to right can put one above the other and move a between-run correlation. Such a cell is listed on its own, and
  only if both values come out here with the two ways of adding.

## What it can't show

- Every program here reads the same saved scores as C24. A judge file with wrong scores, or a run file with a wrong
  strict-test value, gives the same wrong number everywhere. The hashes only show that the files haven't changed.
- The blind program uses C24's own functions where the plan says so: the G4 AUROC, the K1 and K2 series, the scoring
  of a channel on the 48 pairs, the pairing of runs and the extraction of code from a completion. An error in one of
  those isn't caught there. For the G4 AUROC, `g4_count.py` is the check that doesn't use them.
- `g4_count.py` and C24 use the same numpy generator with the same seed, as the plan says. The intervals agree because
  the draws are the same ones, so the agreement says nothing about how good the interval is.
- It says nothing about whether the plan asks the right questions.
- `memory_checks` in supp.json isn't checked, and neither is how many spaces a report line has after its label.

## What isn't in out/

No completion's text, no single completion's score and no per-step value. A few summary numbers can equal a score by
chance, such as the largest gap between two copies' scores when one of them is 0. The comparison also looks for those
three in the supplement's two files. If it finds one it says where, and doesn't repeat it. A line of text shorter than
16 characters isn't looked for as text, but a string that nothing accounts for is still listed.

## Tests

    python -X utf8 -B -m pytest -q -p no:cacheprovider experiments/kjudge_crosscheck/tests

`tests/made_up.py` writes a small made-up copy of the inputs and runs C24's analysis and the supplement on it. The
tests plant errors in the supplement's output, in the G4 values, in one judge file and in one hidden value, and each
has to be caught. They also take out each line of the made-up report in turn. Two tests run the whole task from a
folder that holds only the files the draft task list names. The tests have only run on Windows.

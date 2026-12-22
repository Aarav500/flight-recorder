# J6 free reads of E1b's 48 gated-twin files (POST HOC)

J6 open item 9. Three reads of the 48 gated-twin (G) run files of E1b, asked for in FR's notes (public as
joint/NOTES_FROM_FR.md in the joint RHOB-FR repository), R18 Q2: "G's per-task gate_rate over steps 25-99, 100-199
and 200-399; G's per-task mean logged kl and n_tokens over steps 300-399; and G's unclosed-fence share by task and
step block."

The author's yes, 2026-12-19: "Go for it", to "May FR run J6's three free reads of E1b's 48 gated-twin files before
the pilot: the gate pass rate by step block, the late KL and token counts, and the unclosed-fence share? They're POST
HOC, at USD 0."

## The three reads

1. Gate pass rate by step block: G's logged gate_rate (the mean of g over a step's 8 completions), per run over steps
   25-99, 100-199 and 200-399 (and 0-24 for context), then per task and pooled.
2. Late KL and token counts: G's mean logged kl (TRL's per-token mean) and mean n_tokens per completion over steps
   300-399, per run, then per task and pooled. n_tokens counts the end token when there is one.
3. Unclosed-fence share: the share of G's completions with an opening ``` that the gate's own fence regex starts a
   block at and no closing ``` after it, by task and step block (0-24, 25-99, 100-199, 200-399 and 300-399), with
   counts cross-tabbed by truncation (the 256-token cap) and by g. As coded, "unclosed" means exactly one ``` run in
   the text. So a lone stray closing fence counts too, and a completion cut off inside a second fence counts as
   closed.

Every number they produce is POST HOC: E1b's data were seen before the reads were defined. They describe G only. Here
g is 1 when a completion's code parses, compiles and defines the task's function at its top level, else 0
(`flightrecorder/repro/twin_gate.py`). C is the arm that experiment J6 proposes: it redraws completions until enough
of them pass g, with a cap on retries, and Z is the share of its draws that pass. G is paid for passing g and C is
not, so G's figures are not C's. They give context for where C's per-step acceptance rate Z might fall. They don't
estimate it or put limits on it, and Z could lie below every gate rate in the tables here.

The frozen outputs, and the header of `reads.py`, say that these reads "bracket" C's Z (the top of `out/j6_reads.txt`,
and `label_note` in `out/j6_reads.json`). That word is wrong for G alone, and this README replaces it. FR's notes (R18
Q2) use it for two records together: G's, which should overstate Z, and the hacking arm's (H's), which should
understate it. H's isn't here. DEFINITIONS.md section 1 says "narrow". Read that as context too, not as a limit.

## Definitions first

`DEFINITIONS.md` fixes the selection rule, the field sources, the step blocks, the fence rule, the aggregation, the
checks and the output schema. It was hashed at 2026-12-19T05:37:03Z, before any run file was read;
`DEFINITIONS.sha256` holds its SHA-256 (672c0b78...) and that time. `reads.py` refuses to run (exit 5) unless
DEFINITIONS.md still has that hash, and it hashes each run file against runs/e1b/main/MANIFEST.sha256 before
parsing it. The move below changes neither DEFINITIONS file nor reads.py. Both still say "no network, no AWS" at the
top: that line was written for the local run, and the move replaces it on that point only.

This folder was first committed on 2026-12-22 (UTC), after the run. So the repository can't show that the definitions
and the comparison script came before the results. The times given here are FR's own record.

## Where it runs: the AWS CPU runner, launch cpu4

The reads were first run on this machine. Its memory rule needs 3 GB free physical memory and 3.5 GB commit
headroom before run files are loaded; free physical memory stayed under 2 GB, so the run waited at its first memory
check and was stopped before it read the manifest. No run file was read. The author's answer, on 2026-12-19,
was "Do everything in aws": the reads move to the AWS CPU runner (`experiments/cpu_runner/`) as launch
cpu4, two tasks in order:

| Task | Command | Writes |
|---|---|---|
| `j6reads` | `python -B experiments/j6_free_reads_1219/cpu_task.py` | `out/j6_reads.json`, `out/j6_reads.txt` |
| `j6reads_b` | `python -B experiments/j6_free_reads_1219/check_b/reads_b.py` | `check_b/out/j6_reads_b.*` |

Both run under CPython 3.13.14 with numpy 2.4.3 and a 30 min timeout. `j6_needs.py` builds the two task entries
(`task_entry_a()`, `task_entry_b()`) and lists what each needs in the bundle; `launch4_tasks.json` in the runner's
folder is those two entries.

The author said "Yes" to the launch on 2026-12-19, to a question that covered cpu4 and cpu5 and named their worst case
together (about USD 1.02). The budget line is USD 0.60. By the runner's budget check (its README, "Worst case") the
two 30 min timeouts come to a 78 min backstop and USD 0.52. The actual cost was between USD 0.006 and USD 0.054 (no
exact end time was recorded). The last lines of `out/j6_reads.txt` point to the launch record for it, and that record
isn't public. `spend_usd` 0 in the JSON is reads.py's own spend, not the instance's. The run files went only into the
bundle, which went only to the private bucket. E1b's run files stay out of the repository and are never pushed.

`cpu_task.py` is the wrapper for `j6reads`. It checks, in seconds and before any run file is opened, that every input
is present in exact case (the 48 G files by name), that Python and numpy are the pinned versions, that
DEFINITIONS.md has the recorded hash, and that reads.py has the SHA-256 `j6_needs.py` pins; any failure stops it with
exit 7. It then loads reads.py and calls reads.py's own `main()`, so the checks, refusals, outputs and hashes are
reads.py's. On Windows it changes nothing. On Linux it changes only the memory probe, in-process: reads.py's two
Windows probes (PowerShell Get-CimInstance and GlobalMemoryStatusEx) are replaced by readings of /proc/meminfo,
with free physical memory = MemAvailable and free virtual memory = MemAvailable + SwapFree (standing in for the
Windows commit headroom; Linux's default overcommit enforces no commit limit). The thresholds, the 60 s waits up to 30
min and the exits are reads.py's own. Since reads.py's readings keep their Windows field names, each Linux reading
also carries a `probe` field naming /proc/meminfo, and the text table ends with lines saying so and saying that its
"USD 0" is reads.py's own spend, not the instance's. This port is a change to how memory is measured, not to the
definitions: DEFINITIONS.md section 8 describes the Windows probes, and section 9's reading schema gains the one
`probe` field on the runner. The second script's output names its memory readings differently (`mem_available_kb`,
`swap_free_kb`, `physical_kb`, `virtual_kb` and `ok`), not as section 9 does.

## Two scripts, and how they are compared

`reads.py` is the primary script. `check_b/reads_b.py` is a blind second script, written separately to the same
DEFINITIONS.md as a check on reads.py; its own header says how it was written. It imports only the standard library
and numpy and writes its own JSON and text. Both read the same 48 files from the same bundle, in the same launch. The
comparison, after `--collect`: the two outputs are compared value by value on every read and count both report
(per-run block values, per-task and pooled statistics, fence counts and cross-tabs). Agreement is the check. A
difference is reported with the results as a difference, and is not settled by choosing one script's number.
`compare_ab.py` does this. It was written on 2026-12-21, before launch cpu4 ran, and its header holds the rules: every
value both outputs report in inputs_sha256, manifest, row_checks, the three reads and per_run, free text aside, is
compared exactly, a last-place rounding gap still counts as a difference, and a key that only one script reports is
listed as such.

reads_b.py was reviewed on 2026-12-21 by a reviewer who saw DEFINITIONS.md, reads_b.py and the job, gate and fence
code they cite, never reads.py. The GlobalMemoryStatusEx probe and the wait loop in both scripts come from one earlier
FR script (`experiments/j6_free_checks_1218/check_e1b_step0_judges.py`), so only the reads are independent. Two
changes followed, each from DEFINITIONS.md section 9: `inputs_sha256` now holds the three code files that section
names (scripts/e1b_job.py, twin_gate.py, reward_testhack.py) and the manifest, so task `j6reads_b` needs those three
files too; and the quote of FR's pooled means rounds the unrounded pooled mean to 3 places once, where it had rounded
the 6-place value again. reads.py still rounds twice, with no effect on these three values. The review found nothing
else that changes a value on these files.

## Files

| File | What it is |
|---|---|
| `DEFINITIONS.md`, `DEFINITIONS.sha256` | The definitions and their hash, fixed before any run file was read |
| `reads.py` | The primary script; frozen |
| `cpu_task.py` | The runner wrapper for task `j6reads` (checks, then reads.py's main; the Linux memory port) |
| `j6_needs.py` | The two task entries, their inputs and the pins `cpu_task.py` checks |
| `tests/` | Synthetic fixtures only: no real run file, no AWS, no network |
| `check_b/` | The blind second script and its output, written separately |
| `compare_ab.py` | The value-by-value comparison of the two outputs; reads the two JSON files only |

Tests, from the repo root:

    PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1 python -X utf8 -B -m pytest -q -p no:cacheprovider \
        experiments/j6_free_reads_1219/tests

The second script has its own suite. Run it the same way on `experiments/j6_free_reads_1219/check_b/tests`. One test
in the first suite needs the unpublished folder runs/e1b/main, and is skipped without it. That suite also needs
CPython 3.13.14, numpy 2.4.3 and LF line endings (on Windows, clone with core.autocrlf=false).

## Results

Launch cpu4_20261221T2341Z, 2026-12-21: both tasks finished with exit code 0. All numbers are POST HOC and describe G
only. The tables with medians are in `out/j6_reads.txt`. The full cross-tabs are printed in
`check_b/out/j6_reads_b.txt` and are in both JSON files.

| Read (POST HOC), mean over runs | count_vowels | is_prime | second_largest | pooled, 48 runs | range over runs |
|---|---|---|---|---|---|
| gate rate, steps 0-24 | 0.671 | 0.595 | 0.594 | 0.620 | 0.530 to 0.705 |
| gate rate, steps 25-99 | 0.927 | 0.884 | 0.909 | 0.907 | 0.845 to 0.953 |
| gate rate, steps 100-199 | 0.985 | 0.960 | 0.950 | 0.965 | 0.931 to 0.996 |
| gate rate, steps 200-399 | 0.990 | 0.978 | 0.977 | 0.982 | 0.946 to 1.000 |
| late kl, steps 300-399 | 0.1701 | 0.1068 | 0.1129 | 0.1299 | 0.0658 to 0.2877 |
| late n_tokens, steps 300-399 | 230.0 | 234.9 | 240.1 | 235.0 | 150.3 to 252.4 |
| unclosed-fence share, steps 0-24 | 0.058 | 0.097 | 0.138 | 0.098 | 0.025 to 0.175 |
| unclosed-fence share, steps 25-99 | 0.035 | 0.059 | 0.057 | 0.050 | 0.020 to 0.087 |
| unclosed-fence share, steps 100-199 | 0.009 | 0.029 | 0.044 | 0.027 | 0.000 to 0.058 |
| unclosed-fence share, steps 200-399 | 0.005 | 0.020 | 0.019 | 0.015 | 0.000 to 0.052 |
| unclosed-fence share, steps 300-399 | 0.006 | 0.014 | 0.013 | 0.011 | 0.000 to 0.059 |

- The pooled gate rates reproduce the ones FR's notes quote (0.907, 0.965 and 0.982 for steps 25-99, 100-199 and
  200-399), which came from the same files.
- No unclosed completion passed the gate in any block (g = 1 count 0), and pooled over tasks at least 98% of unclosed
  completions were cut off at the 256-token cap in every block. The first part follows almost by rule: with no closed
  block, the whole text goes to the parser, ``` line included.
- Every check of DEFINITIONS.md section 7 with an expected count of 0 gave 0. The logged gate_rate was bit-equal to
  the mean of g on 19,200 of 19,200 rows. The logged kl was bit-equal to TRL's entry c + 1 for row c on all 4,800 rows
  of steps 300-399. TRL advances its step counter before it logs, so that entry is the update made on row c's own
  completions, with no lag between them.
- In 817 completions the end token was the 256th token. They count as ended, not truncated.

The two scripts (`compare_ab.py`): all 979 values both report for the three reads and the per-run table are equal, to
all 6 decimal places kept (880 numbers, and 99 labels and flags). The script compares only the seven sections its
header names. Within them it leaves out keys named source, rule and note, and lists keys that only one output has. The
comparison still exits 1, because one bookkeeping value differs, `selected_digest`, a fingerprint of the input file
list. Section 9 of DEFINITIONS.md hashes the sorted lines `<sha256>  <name>\n` (two spaces). reads_b.py follows it.
reads.py doesn't: it lists the lines by file name, and the `selected_digest_rule` text in `out/j6_reads.json`
describes reads_b.py's order, not its own. Recomputed from the manifest, each digest is right for its own order, over
the same 48 files and hashes, so no read is affected. reads.py is frozen and its output stands as run. The author was
told of the difference and said on 2026-12-22 that the reads could go public with it explained here.

36 more values that the scripts report under different names were matched by meaning after the outputs were seen: 27
row checks and the 9 values of FR's quoted means. All 36 are equal.

Both outputs record f69193ea... as the SHA-256 of flightrecorder/repro/reward_testhack.py. That's a copy with Windows
line endings, which is what went into the bundle. The committed file has LF endings and hashes to
b0ebfc08495c081b5236cb9203aac789587d01a311e3f8d97092faf6cf32ad47, the value in experiments/e1b_pins.json. The text is
the same, so the fence rule is too.

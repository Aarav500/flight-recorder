# Recount of the registered tables from public files

`recount.py` recounts the registered E1 and E1b tables and compares every value with the committed reports,
`../e1_primary_report.txt` and `../e1b_primary_report.txt`. It needs Python 3 and numpy, and reads only files in this
repository. From the repository root:

```bash
python experiments/reproduce_registered/recount.py
```

It prints one line per value, `same` or `DIFF`, and exits with 0 when none differs. `--study e1` or `--study e1b` runs
one half. `expected_e1b.txt` is the output of the E1b half.

| Study | Starts from | Checks |
|---|---|---|
| E1 | the 48 run files in `../../runs/e1/main`, per-step values only | the primary, its 90% interval and the 25 secondary rows |
| E1b | the event and alarm steps, window maxima and audit scores in `../e1b_primary_results.json` and `../e1b_explore/out/xb4.json` | the primary, its threshold and 90% interval, the 25 secondary rows and the 12 audit AUROCs |

What it doesn't check:

- E1b's per-step data aren't public, so for E1b it checks the counting and the tests, not the step from raw series to
  alarms.
- It doesn't rerun the registered scripts, which import modules that aren't in this repository. It's a separate
  implementation of their scoring, written after both results were known.
- It doesn't cover the planted controls, the bootstrap intervals or the permutation p-values.

**Status, 2026-12-21.** The E1b half has been run and all 42 values match. The E1 half hasn't been run on the real files
yet. It has only been tested on small made-up runs.

It adds no result. The unit is the training run, and these are the same 144 runs as everywhere else here.

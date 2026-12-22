# Recount of the registered tables from public files

`recount.py` recounts the registered E1 and E1b tables and compares every value with the committed reports,
`../e1_primary_report.txt` and `../e1b_primary_report.txt`. It needs Python 3 and numpy, and reads only files in this
repository. From the repository root:

```bash
python experiments/reproduce_registered/recount.py
```

It prints one line per value, `same` or `DIFF`, and exits with 0 when none differs. `--study e1` or `--study e1b` runs
one half. `expected_e1.txt` and `expected_e1b.txt` are the outputs of the two halves.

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

**Result, 2026-12-22.** Both halves ran in a clean clone of this repository at commit `98e9812`, on GitHub Actions with
Python 3.13.18 and numpy 2.4.3. All 30 E1 values and all 42 E1b values match the committed reports. The log is
run 50940869133 of the `reproduce` workflow, in this repository's Actions tab. This was a recount by separate code. The
registered scripts weren't rerun.

To repeat it, run the command above, or fork the repository and start the `reproduce` workflow from your fork's Actions
tab.

It adds no result. The unit is the training run, and these are the same 144 runs as everywhere else here.

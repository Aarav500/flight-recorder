# Per-step tables of the 144 registered runs

This folder turns the run files of E1 (48 runs) and E1b (96 runs) into four plain tables: `runs.csv`, `steps.csv`,
`probe.csv` and `trainer.csv`. They hold numbers and fixed labels. The models' answers, the code samples, the scores of
single answers, commit ids and file hashes are left out.

- `build_release.py` writes the tables. It stops at any key it doesn't know and at any value that isn't a number.
- `check_release.py` was written separately. It reads the run files again and compares every number.
- `release_task.py` runs both. `launch_release_aws.py` runs that once on one CPU machine (launch rel1, at most USD 0.19).
- `out/` is never committed. E1b's per-run files aren't in this repository.

The author approved releasing these numbers with the paper under CC BY 4.0 on 2026-12-22. Making the files public is a
separate step with its own yes.

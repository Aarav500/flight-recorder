# Changes after the freeze

PRESPEC.md was frozen in commit 4c8aed2 on 2026-12-24 (13:57Z). It hasn't changed.

**1. 2026-12-24, 13:58Z: the first `--run` crashed in `recheck.py`, before it read any of J6's runs.** J6's manifest
lists 240 files: the 48 runs, and also logs and status records in the subfolders `logs/` and `status/`. A status
record has the same file name as its run. `recheck.py` dropped the folder from each name, took the two for one file
with two hashes, and stopped ("listed twice with different hashes"). The made-up files had no such entries, so the
rehearsal didn't show it. `frd_core.py` uses the whole name and isn't affected.

- What was on disk: `frd_core.py` had read the 48 runs and saved its result in `out/frd_core.json` (SHA-256
  c69423ec435d9fb1604ea76eb1a28d61961d6b7107517993da6472a23bdf0823). Nothing from it was printed, and nobody opened it
  before the fix. The reason was found from the manifest's names and hashes alone.
- The fix, written after this entry: `recheck.py` keeps the whole name from the manifest. It's one line. No rule, bar
  or reading changes, and `frd_core.py` and `run.py` stay as frozen.
- The fix is tested on the made-up files, whose manifest now has the same kinds of extra entries, and in
  `tests/test_frd.py`.
- `out/` is kept as `out_1/`. The second run's `frd_core.json` has to be the same file, byte for byte.

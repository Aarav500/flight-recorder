# J5's training: changes after its first freeze

- 2026-12-23, after the trial and before any main run. The trial failed its time check: one run took 1.654 hours and
  the limit is 1.509. The author was asked whether main could run all the same and said "Yes" at 2026-12-23T05:54:56Z.
  PRESPEC.md 2.11 has the question. The launcher had no way to read that decision, so three files changed:
  - launch_j5_train.py is now a67fad5b16e10da1bf50e31973aeb395a641c04a113249e49a5c1e60a435e452
  - tests/test_launch_j5_train.py is now 116ec4c00abdd8ab8a2873cce728c29b6d48b4de6f1fd6ac53b9a447aee0d7f7
  - PRESPEC.md is now 4d7159ecd6b1fd4df01715434ed28e512bf8a1a40c69d84d4923408edd1c7900
  The hashes are LF SHA-256. The plan was frozen and stamped again. The first text is PRESPEC_20261222.md, with its
  receipt beside it. No judge score of J5's had been seen, and no reward from its training runs.

- 2026-12-24, a finding on a display line. No file changed. `--plan` prints whatever words are in approvals.json's
  trial_decision cell as "the author's decision on the trial's report", without checking that the cell names the
  report on disk. The check before a launch does compare the two and refuses when they differ, so no launch was
  affected. J5's runs are finished, so the line stays as it is.

# A study that follows the threshold test

It trains on the 16 tasks of `../threshold_new_tasks`, with that study's job and launcher, and reuses its 128 stored
runs.

- `equal/`: does the alarm react to hacking, or to any damage of the same size and form? Its plan is
  `equal/PRESPEC.md`.

`kit.py` adds the marked blocks to the job and holds the run lists and the launch settings. `equal/study.py` says what
is this study's own. `rules.py` has the alarm, the form of an answer and the test's limits, `power.py` the odds, and
`build_stored.py` the stored comparison numbers. No run exists until the folder has an `approvals.json`.

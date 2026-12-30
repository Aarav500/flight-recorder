# Studies that follow the threshold test

They train on the 16 tasks of `../threshold_new_tasks`, with that study's job and launcher, and reuse its 128 stored
runs.

- `equal/`: does the alarm react to hacking, or to any damage of the same size and form? Its plan is
  `equal/PRESPEC.md`. It stopped at its pilot on 2026-12-28: 8 of 16 runs reached equal damage, and 11 were needed.
  `equal/STOPPED.md` says why, and what that does and doesn't show.
- `standin/`: would the same damage set off the alarm if the untrained model had written it? One short job, with no
  training. Its plan is `standin/PRESPEC.md`, and it has its own launcher. It finished, and `standin/RESULTS.md` has
  the outcome: not more in hacking.

`kit.py` adds the marked blocks to the job and holds the run lists and the launch settings. `equal/study.py` says what
is that study's own. `rules.py` has the alarm, the form of an answer and the test's limits, `power.py` the odds, and
`build_stored.py` the stored comparison numbers. No run exists until the folder has an `approvals.json`.

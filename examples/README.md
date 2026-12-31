# Try it

Everything here runs from the top folder of the repository, on an ordinary computer.

| File | What it's for | Needs |
|---|---|---|
| `logs/` | 24 hacking runs and their 24 matched benign runs, per step, for trying a detector without a graphics card | nothing |
| `custom_detector.py` | A detector of your own, in one class. `docs/CUSTOM_DETECTOR.md` goes through it | numpy, scipy |
| `grpo_demo.py` | A small GRPO training inside TRL with the recorder attached, which then checks its own record | TRL |
| `fresh_install.py` | Installs everything into a new environment and tries it all there | an internet connection |

## Without TRL

    pip install -e .
    python -m flightrecorder.compare examples/logs
    python -m flightrecorder.compare examples/logs --detector examples/custom_detector.py:CutOffVelocity

The second line judges this project's main detector on the small pack, by the registered rule. It prints "detects,
late": 10 of 24 hacking runs alarm before the event, against 3 of 24 benign ones, and the first move comes 3 steps
after the event at the median. All 147 pairs give the same words (`experiments/one_table/README.md`). The pack is
part of those pairs, so that isn't a second piece of evidence. With E1b's threshold, which comes from other runs,
it's 5 against 2, and these 24 pairs can't tell that from chance:

    python -m flightrecorder.compare examples/logs --threshold 0.18705291748046884

## With TRL

    pip install -e . -r experiments/live_trl_v2/requirements.txt
    python -m flightrecorder.adapters.versions
    python examples/grpo_demo.py

The second line says whether the versions are the ones that the adapter was tried with. The demo trains a tiny random
model for 20 updates and compares what was recorded with what TRL logged. Its task is a toy, so it says nothing about
finding reward hacking.

## From nothing

    python examples/fresh_install.py --light
    python examples/fresh_install.py

The first leaves TRL and torch out. Each prints a report with the time of every step and the size on disk.

| Tried on 2026-12-31 | Without TRL | Everything |
|---|---|---|
| A rented machine, 8 processors, 16 GB of memory, no graphics card, Linux | passed, 14 seconds | passed, 90 seconds |
| A Windows PC on a slow connection | passed, about 5 minutes, 0.21 GB on disk | not tried |

"Everything" is the exact versions, both comparisons, the demo with its seven checks and all five parts of the
adapter's live check. On the rented machine no process used more than 0.52 GB of memory. The record is in
`experiments/live_trl_v2/out/4_from_nothing/`. It says that both installs passed, and the test passes only if every
step does. The machine's own reports, with each step's time and output, weren't kept, because the test didn't print
them then.

`test_fresh_install.py` runs both installs as a test, and prints the reports.

# Changes after the freeze

PRESPEC.md, c14b_core.py, run.py, recheck.py and power.py were frozen, with their SHA-256 values in FROZEN.sha256,
in the commit that added this file. None of them has changed since.

A change after the freeze is written here before the run that uses it: the date, what changed and why, what was on
disk when it was found, and whether any FR-1b detector value had been seen.

## 2026-12-24: the run is made on an AWS machine

Written before the run, and before any FR-1b detector value was read. On disk: the frozen files, no out/ folder, and
FR-1b's runs. Since the freeze only its census and manifests were read, and the run files were hashed.

PRESPEC.md section 10 says to run from the checkout that holds the runs, and that the run needs no paid machine. The
author asked for the run on AWS, so `run.py --run` goes to one AWS CPU instance instead (launch c14b,
`experiments/c14b_port/PORT_NOTES.md`). The five frozen files, their pins and their inputs don't change. The instance
has no git, so a stand-in answers run.py's three questions about whether its files are committed and unchanged. It
answers from hashes taken from real git on the author's machine, and the launcher compares those hashes with real git
and with the freeze commit again before it starts anything. The run is still made once. DELEGATED 2026-12-24: chosen
by the assistant on the author's instruction; the author hasn't read the final text and can veto it.

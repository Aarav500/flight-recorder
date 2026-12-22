# Deviations and dated notes after the freeze

Section 14 of PRESPEC.md. No pin and no registered commit has changed so far.

## 2026-12-22: the three smoke legs' measured hours corrected before the neutrality gate ran

Written after the three smoke legs ended and before the neutrality gate read any of them.

What happened. AWS gives no end time for an instance that powers itself off, so the launcher's `measure_hours()` counts
from the launch to the first status read after the end. That read came at about 20:04Z, because the login on the
author's computer had stopped working. The launcher then wrote all three hours down as final, and a final figure is never
changed by the code. So the recorded hours include up to an hour and a half after the instances had gone.

The correction. Each figure is now the time from AWS's launch time to the `exit` line of the instance's own boot.log,
which is written just before it powers off. It leaves out the last few seconds of uploads and the power-off itself.

| Leg | Launched (UTC) | boot.log exit (UTC) | Hours as recorded | Hours corrected |
|---|---|---|---|---|
| smoke_a | 2026-12-22T17:23:03Z | 2026-12-22T18:35:22Z | 2.6840 | 1.2053 |
| smoke_b | 2026-12-22T17:24:37Z | 2026-12-22T19:31:58Z | 2.6630 | 2.1225 |
| smoke_c | 2026-12-22T17:25:41Z | 2026-12-22T18:39:40Z | 2.6499 | 1.2331 |

Why it matters. The gate takes its B to A hours ratio from these figures. As recorded the ratio is 0.992, which would pass
the 1.30 rule of section 12. Corrected it's 1.761, which is above it, so the main queue waits for the author's words. The
correction makes the launch rule stricter. It changes no run, no result file, no pinned file and nothing in the
neutrality verdict's own test.

The author's words. "Yes, do that", to "Should I copy the three runs' results from your AWS storage to this PC, correct
the recorded hours with a dated note pushed to the private repo, and run the check?"

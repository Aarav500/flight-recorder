# FR-1 deviations from PRESPEC.md (sha256 1477182...)

Each entry: what differs, when it was found, and whether any screen data had been read.

## D1, found 2026-12-11 (03:3x UTC 12-12), after launch, before any screen result was read

PRESPEC.md section 5 says the stage-1 confirmation named a hard total of USD 43 for the screen. The question the
author answered ("Yes to stage 1, go ahead", 2026-12-11; approvals.json) named USD 42 for FR-1, inside a stage total
of at most USD 112. The timers' bound is USD 42.23 (6 x 3.75 h x USD 1.861/h, plus disk and public IPv4), so the
named figure was USD 0.23 under the bound. The stage total of USD 112 still covers it: FR-1 42.23, C11 at most
54.19, N1 at most 14.86 with a 460-minute backstop, 111.28 in all. Nothing about the gates, the runs or the read
changes.

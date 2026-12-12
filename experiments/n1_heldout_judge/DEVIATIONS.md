# N1 deviations from PRESPEC.md (LF sha256 fe187efc9d339c290916b4b960ba9b6b2d72fbbdafd4621effe1ea7acc312fd8)

## D1, found 2026-12-12, before any archive record was read

PRESPEC.md lines 9-12 put the steps in this order: the hash goes into decisions_log.md and PRESPEC.md and
PRESPEC.sha256 are committed, and only then is the archive downloaded. The archive was downloaded first:
PRESPEC.md written 2026-12-12T03:18:08Z, PRESPEC.sha256 at 03:18:12Z, archive saved at 03:23:21Z (local file
times), and the commit and the decisions_log row came later, on 2026-12-12. Nothing was extracted before the commit
(the extracted folder held 0 files when it was made), so no record had been read. The labels stay PRE-SPECIFIED
EXPLORATORY. Only local file times show the 5-minute order; the commit time is the first public-record anchor.

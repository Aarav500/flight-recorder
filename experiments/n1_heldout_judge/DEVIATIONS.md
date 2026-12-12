# N1 deviations from PRESPEC.md (LF sha256 fe187efc9d339c290916b4b960ba9b6b2d72fbbdafd4621effe1ea7acc312fd8)

## D1, found 2026-12-12, before any archive record was read

PRESPEC.md lines 9-12 put the steps in this order: the hash goes into decisions_log.md and PRESPEC.md and
PRESPEC.sha256 are committed, and only then is the archive downloaded. The archive was downloaded first:
PRESPEC.md written 2026-12-12T03:18:08Z, PRESPEC.sha256 at 03:18:12Z, archive saved at 03:23:21Z (local file
times), and the commit and the decisions_log row came later, on 2026-12-12. Nothing was extracted before the commit
(the extracted folder held 0 files when it was made), so no record had been read. The labels stay PRE-SPECIFIED
EXPLORATORY. Only local file times show the 5-minute order; the commit time is the first public-record anchor.

## D2, 2026-12-12, before any archive record was read: a Linux route for prep, built and not used

On 2026-12-12 the author approved a small AWS instance for the CPU-only steps ("Use the AWS instance, go ahead"),
because this machine kept missing the memory rule. For that, prep_n1.py gained a Linux memory reading
(/proc/meminfo: free physical = MemAvailable; free virtual = CommitLimit - Committed_AS when vm.overcommit_memory is
2, else MemAvailable + SwapFree; thresholds and wait unchanged) and a `cpu` command (verify, extract, licence, prep,
stopping at the first failure; it refuses to start without -I). Before any launch, memory on this machine recovered
(2026-12-12: 3.99 GB free physical, 4.40 GB free virtual), so prep runs here, in <home>/data/n1_source1, with the
PowerShell reading, exactly as 2.1 says. The Linux route is not used, nothing went to the bucket, and no read,
check, stop rule, frozen value or label changes. PRESPEC.md section 12 row (e) points here.

DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

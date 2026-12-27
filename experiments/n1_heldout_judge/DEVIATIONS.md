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

## D3, 2026-12-12, before any result: a us-east-2 fallback for the launch

The paid launch at 2026-12-12T15:31Z found no g6e.xlarge capacity in any us-east-1 zone (attempt n1_qwen25_7b_a1,
recorded without an instance; its job, lock and input file were uploaded under e1/n1/n1_qwen25_7b_a1/ and are not
used again). The launch is retried in us-east-1 every 30 minutes, up to 8 tries. On 2026-12-12 the author approved a
fallback: "Use us-east-2 if it fails, go ahead". launch_n1_aws.py gained --region=us-east-1|us-east-2 (default
us-east-1). us-east-2 uses the shared table's AMI for that region, which is the same image as J3's route (same name and
build, 20261002), at the same list price; the bucket, instance type, volume, role, boot timer, job and input are the
same. --status and --collect read each launch record's own region. The launcher refuses --region=us-east-2 unless
PRESPEC.md section 12 names it at HEAD (row (f)). No read, check, stop rule, frozen value, cost cap or label changes.

DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can veto
it.

## D4, 2026-12-12, after the N1 run and collect, before any score was read: how the analysis interpreter starts

The launch doc runs analyze_n1.py as `python -B -I`. Under -I the interpreter skips the user site-packages, where this
machine's numpy 2.4.3 and scipy 1.17.1 (E1b's pins) live, so the first try stopped at the import of e1_event, before
any score or record was read (it got as far as the memory check). numpy 2.4.3 is not in uv's offline cache, and
fetching it would be a download. So the analysis runs as `python -X utf8 -B -E -P`: -E ignores every PYTHON*
variable and -P keeps the script's folder and the working folder off sys.path, which is the protection -I was there
for (no module planted next to the data can load; the data folders are never on sys.path); analyze_n1.py adds its
repository folders itself. PRESPEC.md does not name -I. The code, pins, inputs, result and outputs are unchanged; no
read, check, stop rule, frozen value or label changes.

DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can veto
it.

## Note, 2026-12-27: the cost line in the report is an upper limit, not a measurement (not a deviation)

`out/report.txt` says "4 launch record(s), 7.67 measured instance hours; USD 14.41 at list price". The word
"measured" is wrong there. Three of the four attempts got no machine. For the fourth, n1_qwen25_7b_a4, no stop time
was recorded, so the launcher counted its limit: the 450-minute backstop plus 10 minutes, the rule in section 9 of
PRESPEC.md. The machine was requested at 2026-12-12T17:12:30Z, and its own log ends at 17:58:08Z with exit code 0,
just before it shut down. That's about 46 minutes, or about USD 1.43 at the same price. It's worked out from the
log, not from a bill.

The report stays as it was printed. No score, read, check, stop rule, frozen value or label changes.

DELEGATED 2026-12-27: worded by the assistant on the author's instruction; the author hasn't read the final text and
can veto it.

# Lane C notes: the K-judge launcher

Lane C owns launch_kjudge_aws.py, approvals.json, tests/test_launch_kjudge.py, tests/fixtures/launch/ and this file. The launcher is built to CONTRACT.md sections 2, 3.1, 6.3, 8 and 9.4. Nothing here touched AWS: the tests use an in-process fake (tests/fixtures/launch/fake_aws.py) and a stand-in bake (tests/fixtures/launch/fake_bake.py).

Run the tests from the repository root:

```
PYTHONDONTWRITEBYTECODE=1 python -B -m pytest -q -p no:cacheprovider experiments/kjudge_e1b/tests/test_launch_kjudge.py
```

## What's reused, and from where

From experiments/fr1_lrspike/launch_fr1_aws.py, imported read-only as F and never edited: BUCKET, ACCOUNT, BUCKET_REGION, PROFILE, REGIONS, CAPACITY_CODES, approval_problem, policy_allows, client_token, env_problem (with its CREDENTIAL_ENV), aws_argv, s3_argv, resolve, blob, _code, _parse_utc and _write_json. The contract also lists same_as_commit and _git. The launcher doesn't call them: it has its own same_as(), a copy of same_as_commit's rule that reads through module-level blob() and wt_read(), so tests can point it at a fixture tree.

From experiments/n1_heldout_judge/launch_n1_aws.py, copied and not imported (choice D2): redact, the backstop and worst-case math, earlier_cost, relaunch_block, history_problems, caller_problem and check_caller, the user data template, run_spec, the role policy check, instance_info, measure, read_status, status_rows, no_status_warning, print_status, the collector's shape, the lock file and parse_args. Each was changed for the K-judge stage as the contract says.

From scripts/e1b_job.py, read as constants: UV_VERSION, UV_WHEEL_SHA256 and RUN_ARGS.

From Lane B's bake_kjudge_job.py: B.FROZEN and B.bake, imported on first use. The launcher checks B.FROZEN against its own copy of CONTRACT 3 and 4 (order, dtype, data size and hash, row and run counts, the run-ids hash, the source key, each judge's repo and revision, and the lock hash when B.FROZEN has it).

## Delegated choices

Each line below is a choice the contract or the brief left open, or where they disagree.

C1. B is imported lazily, and its FROZEN dict is checked against the launcher's constants before any bake. The launcher reads JUDGES as a dict keyed by judge, a list of dicts with "key" or "judge", or a list of tuples. Any other shape is reported as a refusal.
DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

C2. With no mode on the command line, the launcher runs --plan, which makes no AWS call and writes nothing.
DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

C3. Money follows CONTRACT 8.3 and not the brief's wording. Each earlier launched instance counts its measured hours when they're final from an exact end time. Otherwise it counts the larger of the hours measured so far and backstop + 10 minutes (changed in review round 1, see CF5), at USD 1.87915 an hour. The brief's wording ("earlier launches of this stage at the larger of planned and measured hours") would count at least the plan of 4.18 h (USD 7.85) for every earlier instance. Then no full four-judge relaunch could ever fit, not even after a boot failure, which contradicts CONTRACT 2.5 and 11.1 item 11 (a full relaunch fits while earlier spend is at most USD 4.99). Both rules keep the real spend under USD 22.53 when the measured hours are right. If the author wants the stricter rule, it's a one-line change in earlier_cost.
DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

C4. After the server-side copy, the launcher compares the ETag as well as the size, as the brief asks. CONTRACT 3.1 says ETags aren't compared. J3's data object was put in S3 from this machine with the same `aws s3 cp` path the copy uses, so the part size should match and the ETag with it. A mismatch refuses after the copy and records the run id without an instance, so that prefix is never reused. --dry-run prints the source's ETag so the main session can see it first. The job checks the data's SHA-256 on the instance in any case.
DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

C5. The relaunch rule's "a result.json left in the prefix" is read this way: it refuses unless the status shows a stall, an outside stop or a crash (rc "stalled", "interrupted" or 143, or phase "aborted"). The job writes the index in a finally block on SIGTERM too (CONTRACT 6.2), so its presence alone can't mean the job ended on its own. rc 0, 2, 3, 124 and 137, phase "stopped" and phase "done" always refuse.
DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

C6. "Collected first" means runs/kjudge/results/<run_id>/MANIFEST.sha256 exists for every earlier launched run id. An empty manifest, left by --collect --accept-partial when nothing was scored, counts. A judge is done when a collected result_<key>.json matches its manifest line and has status complete or gate_failed. A relaunch bakes only the judges that aren't done, in frozen order, and the minimum backstop uses that count.
DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

C7. Any failure after the first write under the run prefix writes a launch record with instance_id null, so the next launch uses the next run id. Since review round 1 the record also says why (launch_outcome, CF1): a failure before run-instances, or capacity codes in every subnet, is "not_launched"; a run-instances outcome that can't be read is "unknown" (CF2). Whenever run-instances was reached, the message names the Name tag to look for.
DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

C8. --plan checks money with runs/kjudge/instance_hours.json as it stands. --dry-run and --submit first measure every earlier instance with describe-instances, and then check money. Of these three, only --submit writes the measured hours to that file (--status writes them too).
DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

C9. "Every file the launch runs" is the EXECUTED list in the launcher, DEVIATIONS.md when it exists, and every repository .py module this process has loaded (tests and dot folders left out). Each must equal its blob at HEAD, the commit the bake reads, with CRLF checkouts of LF blobs counted as equal.
DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

C10. The freeze check (CONTRACT 9.4) reads PRESPEC.sha256's first line that isn't a comment as "<sha256>  PRESPEC.md", with anything after it ignored. A DRAFT marker is the upper-case word DRAFT anywhere in PRESPEC.md, so a mention of PRESPEC_DRAFT.md doesn't trip it, but the bare word does. PRESPEC.md must hold exactly one pins block, and it must pin the files this launch runs. Deviation rows apply in file order, and each must start from the hash in force. The launcher skips pin lines under runs/ and leaves them to the analysis, because it never opens runs/.
DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

C11. A region row is any line of PRESPEC.md, or of a committed DEVIATIONS.md, that holds the word "region" and the region's name. Only us-east-1 and us-east-2 are accepted, and us-east-2 needs such a row at HEAD.
DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

C12. --dry-run accepts a root caller and says so. Only --submit refuses one (without --allow-root and a filled caller_root cell), and it refuses before any further AWS call.
DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

C13. The record's plan_h is the design's expected case for the judges in the launch: 0.30 h of setup, J3's 1.88 h per 7.6B parameters, and the download at 100 MB/s. That's 4.18 h for all four. It's an estimate for the record and never a bound.
DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

C14. The collector checks identity fields for every status. It requires snapshots and the runs table for a complete judge, and checks them whenever they're present for the others. A partial file needs "partial": true, and it's kept only with --accept-partial for a judge with no result file. Result files are written byte for byte and never redacted. Logs and status.json are redacted. A second collect refuses different bytes and is a no-op for the same bytes. Only the latest launched record is collected, as in N1.
DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

C15. --status and --collect refuse --region, because each record carries its own region.
DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

C16. The user data runs the job in /opt/kjudge/run, with job.py, job.py.lock and data.jsonl.gz from S3 beside it. Its second command writes a per-boot stop script (CF6). It sets KJUDGE_STATUS_PATH and HF_HOME. Every 300 s it pushes status.json and each judge's partial and result file when they've changed. At the end it pushes the result files, the index, job.log and boot.log, and then status.json last. The exit trap stops the job, pushes what exists, writes a final rc ("boot-failed", "no-job" or "interrupted") when none was written, and powers off. The watchdog stops the job after 45 minutes without a status change and records rc "stalled".
DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

C17. The client token seed is "kjudge|<commit>|<run_id>" with the region and subnet, through F.client_token. The tags are Name fr-kjudge-<k>, Project flight-recorder-kjudge and Stage kjudge.
DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

C18. --dry-run exits 1 only when an AWS check fails. Local refusals, such as the freeze before step 3 of CONTRACT 9.1, are printed as "--submit would REFUSE" lines and don't change its exit code.
DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

C19. The record rounds worst_usd to cents and plan_h and earlier_usd to four places. hourly_usd is 1.87915.
DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

## Review round 1 fixes (R1-1, R1-2, R1-3, R1-5)

R1-1 was a real hole. A run-instances call that AWS accepted but whose answer was lost was recorded as not launched, counted at USD 0, needed no --relaunch, and the next launch used a new client token, so a second instance could start. R1-2: the backstop is an in-memory timer that a reboot clears, and the money rule never counted an instance past it. R1-3: uv's own exit code 2 was read as "every judge failed a gate". R1-5: redact() left whole ARNs, with IAM user and role names, in printed refusals. Each now has tests (see the test names in tests/test_launch_kjudge.py), and each test fails when the old logic is put back.

CF1. Launch records gain a field, launch_outcome, last in RECORD_KEYS: "launched", "not_launched", "unknown", "found_later" or "absent_later". CONTRACT 8.3's field list doesn't have it. The analysis reads records by run_id and ignores extra fields, so it isn't affected. A record without the field is read from its instance_id.
DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

CF2. Only a listed capacity code (launch_fr1_aws.CAPACITY_CODES) proves that AWS started nothing. Any other end of run-instances (an AWS error with another code, no answer at all, or an answer without an instance id) is tried again with the same client token, 3 tries in all, 20 s apart. EC2 returns the instance it already started for a token and never starts a second. If no try gives an instance, the launcher looks the token up with describe-instances: an instance found is this launch's, none found while AWS answers means nothing started ("not_launched"), and a lookup that fails records "unknown". An unexpected error after run-instances was reached also records "unknown".
DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

CF3. An "unknown" record counts its backstop + 10 minutes in S, and every later --plan, --dry-run and --submit refuses on it (before any AWS call for --submit) until --status settles it. --status looks up all of the record's client tokens (one per subnet of its region). An instance found makes the record "found_later" with its instance id, so it's measured, needs --relaunch and must be collected like any launch. No instance found, while the run prefix holds only job.py, job.py.lock and data.jsonl.gz, makes it "absent_later" (costs nothing, no --relaunch needed). If the prefix holds anything an instance writes (status.json, boot.log and so on), an instance ran and AWS no longer lists it, so the record stays "unknown". --status writes a settlement to launches.json only while runs/kjudge/launch.lock is free. One case this can't see: an instance that ran, failed every S3 push, and ended more than about an hour before the lookup (EC2 stops listing terminated instances after about an hour) would be read as absent. Its cost was still bounded by its backstop.
DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

CF4. The tag scan runs in --status, --dry-run and --submit, in both us-east-1 and us-east-2 whatever --region says. It lists instances tagged Stage=kjudge in the states pending, running, stopping, stopped and shutting-down (the review's four plus stopped). --dry-run and --submit refuse while any of them isn't named by a record, and --status prints a WARNING with the terminate command. A region the scan can't read refuses too, because an instance there can't be ruled out. It needs only ec2:DescribeInstances, which the launcher already uses.
DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

CF5. Money for a launched instance that isn't final from an exact end time is the larger of its measured hours and backstop + 10 minutes. --status, --dry-run and --submit print a WARNING with the terminate command when an instance that's pending or running has been up longer than its backstop + 10 minutes. They also print one when a running instance's status.json is more than 1 h old, because the job writes it every minute and the user data pushes it every 300 s, and after a reboot the old one is still there. The money guard now also says outright when earlier launches already count more than the line.
DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

CF6. The user data's second command writes /var/lib/cloud/scripts/per-boot/kjudge-stop.sh, which runs `shutdown -h now`. cloud-init runs per-boot scripts on every boot, so any reboot powers the instance off, and the shutdown behaviour terminates it. On the first boot, Ubuntu's cloud_final_modules runs the per-boot stage before the user-data stage, so the script doesn't exist yet when that stage runs. It needs no new permission.
DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

CF7. rc 0, 2 and 3 carry CONTRACT 2.4's meaning only with phase "done", because the job writes that phase before it returns any of them, and uv exits 2 on its own errors. With any other phase the end counts as a boot-type failure, so a relaunch is allowed, and --status shows the rc with a star and a NOTE line. rc 124 and 137 keep their meaning whatever the phase.
DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

CF8. redact() replaces a whole ARN with <arn> before the 12-digit and key-id rules. Instance ids (i- with 8 or 17 hex digits) are left whole, so a printed terminate command stays usable: an id of 17 hex digits holds a run of 12 decimal digits about 2% of the time, and the old rule would have mangled it.
DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

CF9. After a successful run-instances, the launcher prints the instance id before it writes the record. It tries the write 3 times, 2 s apart, because runs/ sits on a synced folder. If the write still fails, it prints the instance id, its backstop and the terminate command. The tag scan then warns in --status and refuses in --dry-run and --submit, and the run id's prefix check refuses its reuse.
DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

## Notes for the other lanes

For Lane B: the launcher reads job_path.parent / "job.py.lock" when the bake writes one and checks it's experiments/e1b_uv.lock at HEAD byte for byte. Lane B's bake writes it, which is fine. The job runs with data.jsonl.gz in its working folder and should write status.json at KJUDGE_STATUS_PATH and its result files in that folder. On SIGTERM the job's final phase should be "aborted", not "done", because the relaunch rule treats phase "done" as an end that can't be relaunched. The launcher checks B.FROZEN's LOCK_SHA256 when it's there.

For the main session's integration test: replace L.aws, L.s3 and L.sts_identity with fakes. main() resets L._CALLER, so setting that alone doesn't work. Set L.B to an object whose bake is the worktree bake. With a worktree or test-data bake, --plan and --dry-run print "--submit would REFUSE" lines and still exit 0. Since review round 1, --dry-run, --submit and --status also call `ec2 describe-instances --filters ...` (the tag scan, CF4), so the fake must answer that. Lane C's tests/fixtures/launch/fake_aws.py does. J3's fake may not, and an AssertionError from a fake isn't caught by the scan. Set L._sleep to a no-op, or a retried run-instances waits 20 s per try.

For Lane A and the main session: --submit refuses until experiments/e1b_explore/out/xb4.json is committed, because the pin table pins it (CONTRACT 9.2). Pin lines under runs/ are skipped by the launcher. The bare upper-case word DRAFT anywhere in PRESPEC.md refuses the launch.

## Data shown on screen

The launcher never prints a score. It prints the data SHA-256 as its first 16 characters only (b63003196f621590), and every printed line passes through redact(), so an ARN becomes <arn>, a run of 12 digits becomes <acct>, and instance ids stay whole (CF8). The full data SHA-256 holds a long run of digits, so no code compares it after redact().

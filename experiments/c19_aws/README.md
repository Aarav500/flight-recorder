# C19's third blinded run on AWS

One launch of one job: C19's third blinded run, on made-up data (C19's PRESPEC.md section 6b, DEVIATIONS.md D1).
This folder holds no result. The run's files come back to experiments/c19_protocol_tests/blinded3/.

    python -B experiments/c19_aws/launch_c19_aws.py --plan                      no AWS call
    python -B experiments/c19_aws/launch_c19_aws.py --dry-run --allow-root      read-only AWS checks
    python -B experiments/c19_aws/launch_c19_aws.py --submit  --allow-root      spends money
    python -B experiments/c19_aws/launch_c19_aws.py --status  --allow-root
    python -B experiments/c19_aws/launch_c19_aws.py --collect --allow-root

- **Money.** One c7i.2xlarge for at most 260 minutes: USD 1.62, worst case. That's this folder's whole limit, so a
  second launch is refused. The CPU runner's total and the test runner's total don't count it.
- **Approval.** `--submit` wants approvals.json committed, with the author's instruction and a dated yes to the
  launch and its cost.
- **What must be committed.** The launcher, the job, the task list, C19's pre-spec, deviations and code, and the two
  cache files the study uses. `--submit` refuses otherwise.
- **What is shipped.** The 34 files in launch_tasks.json, to private storage. Six of them aren't in git: two scripts
  under experiments/usd0_1210/causal/ and the four under paper/analysis/ that the CPU runner allows. No run data.
- **The end.** The machine powers off when the job ends, or at its backstop, and power-off terminates it. Run
  `--status` until it's gone: on PAST BACKSTOP somebody has to terminate it by hand.
- **Blinding.** `--status` shows states and times, never the log. Don't open the log before `--collect` has brought
  back verdicts.sha256.
- **Records.** runs/cpu_c19/, never committed: they hold instance ids.

The launcher is the CPU runner's (experiments/cpu_runner/) with this launch's constants set on a private copy. That
folder isn't edited. Tests: `python -B -m pytest experiments/c19_aws/tests`.

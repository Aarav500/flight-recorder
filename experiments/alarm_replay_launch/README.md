# The alarm replay's AWS launch

Runs the locked alarm replay (`experiments/alarm_replay/PRESPEC.md`) once on one small AWS machine. The locked folder isn't
edited. This one only packs the files, starts the four locked programs in the order that plan gives, and brings the result
back. It was built before any run of the replication or of J5 was read for the replay.

There are two launches, `replication` and `j5`. Each runs once and needs its own yes from the author. J5's reading decides
nothing.

## Files

* `alarm_task.py`: what the machine runs. It checks the locked files against their stamped list, then runs `reduce_runs.py`,
  `check_inputs.py`, `replay.py score` and `check_replay.py`, and stops at the first that doesn't end well. It prints the
  result only once `check_replay.py` agrees. It refuses to run in a git checkout, so no run file is read on the author's computer.
* `alarm_needs.py`: `--tasks` writes the list of files to pack. `--check` lists what stands in the way. Both hash run files
  and parse none.
* `launch_alarm_aws.py`: the CPU runner's launcher (`experiments/cpu_runner/`) with this launch's names, limits and storage.
* `approvals.json`: the author's words. They're empty until the yes is given.
* `tests/`: made-up studies only, and no AWS call. One test packs a study of 294 runs as the launcher does, unpacks it in an
  empty folder and runs the job from there.

## What has to be true first

For the replication:

1. Its primary output exists, isn't sealed, and is committed. If it's sealed or holds counts only, there's nothing to score
   and nothing is launched. The plan has both readers say so. Here the launch check says it, at no cost.
2. Its `DEVIATIONS.md` has a dated entry that names this use, committed.
3. Every run it used is on the author's computer, with the hash its manifest lists.

For J5:

1. Its owners agree, and that study's `DEVIATIONS.md` has a dated entry that names `experiments/alarm_replay`, pushed. No file
   of J5's is opened before that entry is there.
2. The run files its export names are on the author's computer, with their listed hashes.

For both: the locked files are the ones that were stamped, the dataset hasn't been scored, and the author has said yes to a
question that names the alarm test, the dataset and the cost.

The checks look for the words of an entry or a yes. Whether they really say yes is read by a person before the commit.

## Cost

Worst case USD 0.19 a launch (`c7i.2xlarge`, 10 min for the job). The limit is USD 0.38, which leaves room for one more try
if a machine fails before the job starts. After any other launch the launcher refuses a second one. The four programs took 76 s on made-up files of the real size and number.

## Steps

    python -B experiments/alarm_replay_launch/alarm_needs.py --tasks replication
    python -B experiments/alarm_replay_launch/alarm_needs.py --check replication

Commit `tasks_replication.json` and the author's words in `approvals.json`. Then:

    python -B experiments/alarm_replay_launch/launch_alarm_aws.py replication --dry-run --allow-root
    python -B experiments/alarm_replay_launch/launch_alarm_aws.py replication --submit --allow-root      spends money
    python -B experiments/alarm_replay_launch/launch_alarm_aws.py replication --status --allow-root
    python -B experiments/alarm_replay_launch/launch_alarm_aws.py replication --collect --allow-root

J5 is the same with `j5`.

## What comes back

* `experiments/alarm_replay/out/<dataset>/`: the report, the result file, one row per run and policy, and the second program's
  check.
* `out/<dataset>/` here, which git ignores: `inputs.json` (per-step numbers, with no answer text and no reward), what each
  program printed, and `record.json` with every exit code and file hash.

If a program stops, or the two programs disagree, nothing is reported until the cause is found, as section 8 of the plan says.
The log then says NO RESULT and shows neither result. The files that come back can still hold them, unconfirmed, so
`record.json` is read first. One case is different: if the results differ only because a number sits at a limit, section 5
makes the result INCONCLUSIVE and shows both, and so does the log.

The plan allows a second run after a stop. It needs, in this order:

1. a dated entry in `experiments/alarm_replay/DEVIATIONS.md` with the fix and what had been seen,
2. both `out/<dataset>/` folders renamed, for example to `out/<dataset>_stopped1/`, and kept,
3. a new launch name and a higher limit in `launch_alarm_aws.py`,
4. a new yes.

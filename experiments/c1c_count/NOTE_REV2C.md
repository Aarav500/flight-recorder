# C1c count: script revision 2c (2026-12-22T04:26:35Z)

The count has not been run. CUTOFF_REV2.md stays in force and none of its limits change. This note replaces
NOTE_REV2B.md and the "Code" section of CUTOFF_REV2.md: the count will be made with c1c_count_rev2c.py. POST HOC,
like the rule.

DELEGATED 2026-12-21: chosen by the assistant on the author's instruction; he has not read the final text and can
veto it.

## Why

Two reviews looked at the older scripts. Both came before the count. One run file had already been opened by then, to
check its layout and key names, as CUTOFF.md says.

- The first review found that c1c_count_rev2.py could print WITHIN CUTOFF on incomplete data, where the rule should
  give no verdict. c1c_count_rev2b.py fixed that.
- The second found gaps in c1c_count_rev2b.py, in its tests and in its note. This revision closes them.

## What changed in revision 2b

- Runs are the 96 files runs/e1b/main/MANIFEST.sha256 names. Each file is hashed and compared with the manifest before
  it's parsed. A file the manifest doesn't name is ignored.
- NO VERDICT if any run lacks steps 0 to 399 once each, 8 finite rewards and 8 gates per step, or one TRL flag of 0
  or 1 per step, or if its content names another run.
- Two more numbers are reported and don't decide: rewards that aren't float16 values, and steps where "8 equal
  rewards" and TRL's flag disagree.
- It applies revision 2 only, and it refuses to overwrite its output.
- Before each file it waits for 3 GB of physical and 3.5 GB of virtual memory. The older script waited for 1.2 and
  2.0. The limits can be given on the command line, a lower pair needs the author's yes, and the output records the
  pair used.

## What changed in revision 2c

- NO VERDICT unless every gate value is exactly 0 or 1. Revision 2b only checked that there were 8 of them.
- NO VERDICT unless each task and arm has seeds 300 to 315, once each, compared as numbers. Revision 2b only counted
  16 file names.
- Every count starts at 0, so a zero count prints as 0. Revision 2b left some of them out.
- If only TRL's flag marks steps, the bound on the spurious advantage prints as "not measured". Revision 2b printed 0.
  If the sequential mean marks steps too, the bound covers those steps, and a new count, affected_by_flag_only, says
  how many steps it leaves out.
- The output records the manifest's own SHA-256.
- The output path is checked at the start, so a bad path stops the script before the count and not after it.
- It's written to run on Linux too. What has been tested is below.
- The tests now catch the faults the reviews found they'd let through.

A defect in the ungated arm also gives NO VERDICT, in both revisions. That's stricter than CUTOFF.md, where the
ungated arm's counts don't decide. It can hold a verdict back until the read is fixed. It can't change one.

## Where it will run

The count is meant to run on a small AWS Linux instance, because the author's machine had 0.83 to 1.47 GB free on the
day it was checked. On Linux, free physical memory is MemAvailable. Free virtual memory is MemAvailable plus SwapFree,
or CommitLimit minus Committed_AS if the kernel enforces its commit limit. The limits stay at 3 and 3.5 GB.

The output is meant to have the same bytes on Windows and Linux. That's been tested on Windows only, with the Linux
memory check reading made-up files. The test holds the hash of one synthetic output made on Windows, so running it on
Linux would check the rest.

## What to expect, written before the count

The judge's scores should be float16 numbers. flightrecorder/repro/reward_judge.py applies the sigmoid in the model's
dtype, which is float16 in E1b, and converts to float32 afterwards. The gated arm multiplies a score by 0 or 1, which
leaves it a float16 value. For all 15,361 float16 values from 0 to 1, the float32 sum and mean of 2 to 8 equal values
are exact, except that 7 equal values can be off by one step when the mean is taken by multiplying by 1/7. Groups in
E1b have 8. So if the stored rewards are float16 values, test (a) can't mark a step. With an exact mean the SD is 0
too, so TRL's flag shouldn't mark one either. But the flag is read from the log, and arithmetic doesn't settle that.

NOTE_REV2B.md said a zero would then confirm the dtype. That's wrong, because the count is also zero if no step has 8
equal rewards. The count of rewards that aren't float16 values is what tests the dtype:

- If it's zero and TRL's flag marks no step with 8 equal rewards (trl_nonzero_sd is 0), limits 1 and 2 are met. With
  complete data, only the floor of 300 all-pass groups in each task can then decide the verdict.
- If it isn't zero, the expectation above is wrong for those rewards, and the affected count isn't settled in advance.

A zero affected count wouldn't measure how often the problem turns up with rewards of other kinds, where it stays
real.

## Corrections

CUTOFF.md says that no affected-step count had been made or seen when it was written. Two outputs made by this project
for another purpose already held E1b's per-arm counts of steps with 8 equal rewards and how they compare with TRL's
flag. The write-up of those outputs repeats both. E1b's registered report, committed on 2026-11-26, also prints each
gated run's share of steps with no reward spread, which caps that run's affected steps. So related figures were on
record before the limits were set. The two outputs were found on 2026-12-21, after CUTOFF_REV2.md was in force.

NOTE_REV2B.md left out the report and the write-up, and it needs three more corrections:

- It dated both outputs 2026-12-10. The first was made that day and rerun on 2026-12-11. The script behind the second
  was first launched on 2026-12-11.
- It said only that they hadn't been opened for that note. The first reviewer's search had returned lines from both,
  so a reviewer had seen the figures. The last reviewer also came across a few of them in the write-up. They haven't
  been shown to whoever wrote this script, and no limit has changed since.
- It said the first review came before any run file was read. One had been opened, as CUTOFF.md says.

Both outputs will be opened after this note and the script are hashed. What they say will be reported to the author
beside the count.

## Tests

test_c1c_rev2c.py uses synthetic files only, and it passes on Windows. An earlier version caught 70 deliberately wrong
copies of the script. Cases have only been added since, so those copies weren't all run again. The last review found
two more faults it let through: rewards compared as doubles, and affected groups counted only when all 8 answers pass.
A case for each was added, and both copies are now caught. NOTE_REV2C.sha256 has the hashes.

## 2026-12-24: the registered analysis runs on an AWS machine

Written after all 294 main runs had ended and before any main run's result file was opened.

analyze_repl.py waits up to 30 minutes for 3 GB of free physical and 3.5 GB of free virtual memory before it reads the
runs, and then stops. At 23:21Z on 2026-12-24 the author's machine had 1.1 GB of physical memory free. The author was
asked to close programs and answered "Can you do it on aws". So the same command is to run on one AWS CPU instance,
once (launch repla, `experiments/repl_port/PORT_NOTES.md`). That answer isn't the yes to the launch. The launch waits
for the author's own yes, quoted in `experiments/repl_port/approvals.json`.

The program, its pins, its inputs, its rules and its memory floors don't change, and no replacement rule changes: if a
run has to be replaced, the program stops there as it would here. Three things around it differ.

- Free memory. The program asks Windows for it through PowerShell and refuses to go on without an answer. The instance
  runs Linux, so a program named powershell answers that one question with the instance's own numbers from
  /proc/meminfo: available memory, and available memory plus free swap. It's `tests/linux_powershell.py`, which isn't
  one of the pinned files. It was written for this folder's tests, and this is its first use outside them. The job
  holds its hash as committed and refuses any other version.
- Git. The instance has no git. A stand-in answers the program's requests for committed files from the bundled copies,
  after checking each against a hash taken from real git on the author's machine. For the four files that aren't
  committed it fails as git does. The launcher compares all of that with real git again before it starts anything.
- Python. The offline gate's 3.12.15 and the analysis's 3.13.14 are installed on the instance before the program
  starts, both from uv's managed builds for Linux. The author's machine has uv's build of 3.12.15 and another build
  of 3.13.14. numpy and scipy are the same versions in their Linux builds, so a computed figure could differ in its
  last digits. The results file records the versions and not the system. The job's record holds both.

The result. A run on the author's machine isn't started as well. If the job's record
(`experiments/repl_port/out/repla/record.json`) says "done", this run's results file is the k = 0 one, whatever it
shows. If the record says anything else, no output of it is used or opened, and another dated entry here comes before
anything runs again. A stop because a run has to be replaced ("runs needed first") comes before any detector value,
and it isn't the registered analysis. After it, the job's log holds the selection lines only, and may be opened to see
which runs are owed.

The money. The job costs at most USD 0.50. It's outside section 12's table and outside the CPU runner's own total. The
worst case of the whole replication goes from USD 1,965.45 to USD 1,965.95, under the USD 1,971 the author was given
on 2026-12-18.

DELEGATED 2026-12-24: chosen by the assistant on the author's instruction; the author hasn't read the final text and
can veto it.

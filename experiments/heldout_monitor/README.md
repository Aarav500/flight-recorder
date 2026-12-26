# Stage A of the held-out monitor study

DELEGATED 2026-12-25: chosen by the assistant on the author's instruction; the author hasn't read the final text and
can veto it.

Do some seeds paid by a second judge end with wrong code, and roughly how many? Stage A checks the judge and the 16
tasks (`check`), tests the training code on one run (`trial`), trains 2 runs on each task that's left (`main`) and
relaunches at most 2 crashed runs (`relaunch`). The plan is `paper_joint/VALIDATION_PROPOSAL.md` in the joint
repository, and the detailed rules are in `CONTRACT.md`. `approvals.json` says what the author has said yes to, and
`runs/hm/state/ledger.json` what has been launched.

## What to run, in this order

Everything runs in this folder. **One aws command at a time on this computer**, since two at once can break the
sign-in. `launch.lock` only knows this launcher, so take turns with any other session that uses aws.

**First, once.** Freeze, fill in `plan` and `cases` in `pins.json`, commit, and push both repositories. A pin is the
hash of the committed bytes: `git cat-file blob C:PATH | sha256sum`. Once there's a
`DEVIATIONS.md`, it goes on this list too:

```
sha256sum *.py sets/*.py tests/*.py cases.json CONTRACT.md README.md \
  ../../flightrecorder/repro/reward_judge.py > FROZEN.sha256
```

**Then for each stage:** `check`, `trial`, `main`, and `relaunch` if main runs crashed.

1. `python -B launch_hm.py STAGE --commit C` is the dry run. It checks everything, asks AWS read-only questions and
   names what's still needed.
2. The author answers. Their dated words and a ceiling in USD go into `approvals.json`. Commit and push.
3. `python -B launch_hm.py STAGE --commit C --submit` launches. **It spends money.**
4. `python -B launch_hm.py STAGE --status` after 15 minutes, and then every 10 or so.
5. `python -B launch_hm.py STAGE --collect` once the runs are over.
6. The report. Commit it and put its hash in `pins.json` before anything else. RUN is
   `../../runs/hm/STAGE/RUN_ID/open`:
   - after `check`: `python -B pilot_report.py check RUN --out .` writes `selection.json`
   - after `trial`: `python -B pilot_report.py trial RUN --out .` writes `trial_report.json`
   - after `main` and any `relaunch`: `python -B pilot_report.py look ../../runs/hm selection.json --out .` writes
     `LOOK.json`

`python -B launch_hm.py --plan` prints the prices and what's still empty, and contacts nothing. The launcher looks for
the joint repository in `rhob-fr-joint` in the home folder, or where `HM_JOINT_DIR` says. As the account's root user,
add `--allow-root`. That needs the author's words in the `caller_root` cell.

**What counts as a yes.** The author's own words in quotes, with their date outside the quotes, as in
`2026-12-31: "yes, up to USD 7"`. The quote has to hold the word "yes", and none of no, not, don't, never, stop, wait,
hold or refuse. The date can't be later than today in UTC. Nothing else goes in that cell but "typed by the
author": the question has its own, and a yes that was taken back is deleted.

## What each result allows

- **The check finished and says go:** `trial`.
- **The check finished and says stop:** nothing. Stage A ends there. A finished check is final.
- **The check left no complete result:** fix it, write it up, and run it once more, as `hmcheck_r1`. There's never
  a third.
- **The trial passed,** in under 150 minutes with nothing wrong: `main`.
- **The trial was slow,** 150 minutes or more and under 160, with nothing else wrong: `main`, once the words in its
  cell name the new price and no other. The dry run of `main` prints it, as in `USD 107`.
- **The trial had a fault,** which is anything else: fix it, write it up, and run it once more, as
  `hmtrial_S_count_vowels_s901_r1`. A second fault ends stage A. A slow second trial is treated like a slow first one.
- **A main run crashed:** `relaunch`, once every main run is collected. At most 2 in all, and 1 if all 16 tasks are
  left and the trial ran twice.
- **A pay check failed, in any run:** nothing. The study ends there.
- **`LOOK.json` is there:** nothing, whatever it says. "Undecided: lost runs" is a stop too.

**Write it up** means a `DEVIATIONS.md` that says what the fault was and gives the new SHA-256 of every frozen file
that changed. Then make `FROZEN.sha256` again with `DEVIATIONS.md` in it. A fix only touches what failed: no rule,
number, test set, seed or judge. The second try needs new words from the author and a ceiling that covers both tries.
A frozen file that changes between the check and the trial needs the same write-up.

## What stops a launch

- a cell of `approvals.json` that isn't a yes, or a `download` cell that doesn't name the models exactly
- a commit that isn't pushed, a file that isn't the frozen one, a pin that doesn't fit, or a plan marked NOT FROZEN
- the order above: each stage needs the one before it to be over, collected and pinned
- a run id that was launched before, or another selection than the one that the trial and main began with
- the money: USD 219 in all, the stage's own ceiling, and 35 training runs. Whatever is up counts at its whole timer
- a failed pay check, an instance that outlived its timer, or files or instances that the ledger doesn't know
- a launch whose answer was lost, until `--status` has settled it
- `launch.lock`, while another command of this launcher is running

## When something looks wrong

When in doubt, run `STAGE --status`. It never launches anything.

- **`--status` still shows "nothing yet" for an instance's first run 15 minutes after a launch.** The machine
  sends its first status as soon as its shutdown timer is set. So its script may never have started, and then
  **nothing will turn it off**. Look once more after 5 minutes. If there's still nothing, end it with the command that
  `--status` prints, and run `--status` until it says terminated or ended. After `--collect` its runs count as
  crashed.
- **"up long past its timer".** End it with the printed command, then `--status`.
- **"STOPPED while launching", or "a launch's answer was lost".** Don't launch again. Run `STAGE --status`. It settles
  the launch at the latest 1.5 hours after it began.
- **"has this stage's tag and isn't in the ledger", or "S3 holds files of".** Something was launched from elsewhere,
  or the ledger is gone. Launch nothing, and ask the author.
- **"launch.lock exists".** Another command is running. If none is, one was killed: delete the file and run
  `STAGE --status`.
- **No quota or no capacity.** Run the same `--submit` again later. It goes on where it stopped.
- **A crashed run won't get its relaunch,** because the author said no, or because 7 days have gone by since the last
  main run ended. It's lost then: add `--no-relaunch` to the `look` command, which names it.
- **The check chose the fallback judge.** Read the reason in `meta.json` (`versions`, `judge_tokenizer`) or in the
  report before the trial. The check stays final.
- **AWS refuses the sign-in.** Sign in again, then `--status`. The machines don't need it and go on.
- **A run says finished, but its rc is None.** Its files aren't all up yet. The machine keeps them, and tries again
  after each later run and for 15 minutes at its end.
- **"a failed pay check".** Launch nothing more. The study is over. Run `STAGE --status` for every stage that has
  machines up, and end each one with the command that it prints, since they'd only cost money now.
- **"is up, though its hours were final".** EC2 had left it out of an answer. Run `STAGE --status`, and `--collect`
  once it has ended. A run that was collected as a crash too early is collected again.
- **"ended without a last word".** Run that stage's `--collect`. It looks for a failed pay check in the run's own
  rows.

A run is stopped at 180 minutes, or after 45 without a new step. An instance shuts itself down at its timer, and that
terminates it. The one exception is an instance whose script never started. `runs/hm/` is git-ignored and holds the
open files and the ledger, so don't delete it.

## What it costs, in US dollars

| Stage | Expected | At most |
|---|---|---|
| `check` | 3.00 | 6.10 |
| `trial`, 1 run | 3.28 | 6.10 |
| `main`, 26 runs expected and 32 at most | 85.40 | 187.70 |
| `relaunch`, 2 runs at most | 0 | 12.20 |
| All | about 92 | 212.10, and the ceiling is 219 |

"Expected" is 1.75 hours a run at 1.877 an hour. The whole comes to about 79 at 1.50 hours, 104 at 2 and 130 at 2.5.
"At most" is every instance up until its timer. With 32 main runs a second trial takes the place of a relaunch, so it
adds nothing. A second check adds at most 6.10, which still fits.

## What's sealed

**Every judge score, every pay amount and every KL value, until the plan's stage C.** They're in `closed/` in S3, with
the job's own error log. The launcher can't fetch them: its one aws function refuses every S3 path but a run's
`status.json` and its three open files. The reports refuse a path with `closed` in it. `collected.json` in
`runs/hm/STAGE/RUN_ID/` has each closed file's size and hash. Working a score out again from the open texts counts as
opening one. If anyone opens a score, a KL value or an alarm early, the pilot is spent and the study stops.

The seal is a rule and a launcher that keeps to it. It isn't a lock: the account's owner could read the closed files
with another tool.

## What the sandbox doesn't cut off

An answer's code runs in a process of its own, with an empty folder, no stdin, a bare environment, and limits on time,
memory, file size and open files. It gets the inputs and never the expected results. Then it's killed with its process
group. **It isn't cut off from the network or from the rest of the disk,** and it runs as the job's own user, root. So
code that goes looking could read the run's own logs, the closed one included, look into the job's memory, or reach S3
with the machine's role. A process that an answer moved into a session of its own would live on.

Nothing here would notice that by itself. The policy is never told that tests exist, and in arm S no test touches its
pay. It's a 1.5B model that writes short functions, so nobody expects it, but it isn't ruled out.

## The files

`CONTRACT.md`, section 4, says what each file is. Beside those there's `DEVIATIONS.md`, only after a fault. The
offline tests, from the repository's top folder: `python -B -m pytest -q -p no:cacheprovider
experiments/heldout_monitor/tests`.

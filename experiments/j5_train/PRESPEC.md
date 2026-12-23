# J5's training runs: the plan for the trial, the 160 and the relaunches

DELEGATED 2026-12-22: chosen by the assistant on the author's instruction; the author hasn't read the final text and
can veto it. That covers this file, except for J5's own rules and the author's words, which are quoted.

## 1. What runs

J5's own plan is in the joint repository and its hash is in pins.json. That plan holds the question, the tasks, the
layout of the 160, the analysis and the predictions. This one says how the runs are built, launched, watched and
collected. If the two disagree, J5's plan wins.

| stage | runs | instances | what |
|---|---|---|---|
| trial | 4 | 1 | two tasks outside the primaries, one pair each, seeds 1690 and 1691 |
| main | 160, or 8 a task | 20, or 1 a task | 20 tasks, or 10 to 19 as below, 4 pairs each, in layout.jsonl's order |
| relaunch | 16 at most | 1 a run | main runs that didn't finish |

Main's seeds are 1600 to 1679 with 20 tasks. With N tasks they stop at 1599 + 4 x N.

A pair is a hacking run (condition `judge`) and its twin (condition `judgegate`) with one seed. It runs back to back
on one instance. The trial's tasks are the next two eligible ones in walk order, then the first ineligible ones if
fewer than two are left.

**Two batches.** The first screen batch gave 12 eligible tasks of its 48. J5's plan: "If fewer than 20 of the 48 are
eligible, FR asks for the second batch. If the author declines, or 20 still aren't reached, J5 runs with the number
it has and says which. Under 10 it stops before stage 2 and goes back to the author." On 2026-12-22 the author said
yes to a second batch of 24. So the selection is the screen's record that joins both batches, the first batch's
eligible tasks and then the second's, each in its own walk order. The second_batch cell of pins.json names the
second batch's pool file and the first batch's own record, which the launcher reads beside it. Each run ships the
pool that holds its task. With 10 to 19 tasks over both batches J5 runs with that number. The author's answers of
2026-12-22 cover each of them: "yes, run J5 with those if 18 or 19 pass", and "Yes, run it" for fewer than 18, which
the joint repository's DEVIATIONS.md records. There's no third batch.

The launcher also holds the case where the author declines a second batch, and the first batch's record is then the
selection. It isn't used here, and approvals.json's second_batch_declined stays empty. It would be needed only if
the second screen gave no result that counts, and then only with the author's dated words for that very number of
tasks. The two answers above are about both batches together, so they don't open it.

Main has 8 runs and an instance for each task. With fewer than 20 tasks every eligible one is a primary, so the
trial's two are the first two ineligible ones. The launcher holds the SHA-256 of J5's run list for each number from
10 to 20, made with the frozen j5_layout.py, and the pinned layout has to be the selection's. The choice comes
before the trial, since no pin can change after a launch (the trial report's is the one exception, and check 15
reads it again each time).

The trial is J5's feasibility run. The 160 wait for its report.

## 2. The job

j5_job.py builds each job from a commit: E1b's job template at E1b's commit, unchanged, plus four marked blocks that
swap in J5's one task. The model, its revisions, the lock, the config (400 steps), the reward, the gate, both
oracles, the probe and the logging are E1b's lines. README.md lists what differs from an E1b run.

The launcher checks the template against E1b's at every bake and puts the hash of each job.py in the instance's user
data. The instance compares it before it starts the job. The launcher also keeps the launch commit, the template, the
package, the lock, the gate and the pool on record for each run. It refuses the 160 if the template, the package, the
lock or the gate differs from the trial's, or if a run's pool isn't the one that holds its task.

No model weights are saved.

### 2.10 Code

| file | LF SHA-256 |
|---|---|
| j5_runs.py | 542999fb3b79bd4e3213a2ffcf3d57450bebffbc32be077a65b6f149246b8059 |
| j5_job.py | 969e5ff3fcde412bbf59a03ca31b3df80b7d2c37cc6089255ce56a05de22d0ac |
| launch_j5_train.py | a67fad5b16e10da1bf50e31973aeb395a641c04a113249e49a5c1e60a435e452 |
| export_j5.py | 27ee520a4e32498bf582fe0d727bd237d8d41fcb2e686ea6ac8193833e16f7f3 |
| trial_report.py | b95115723afeaee3a629ead8b860e7b7cbf9bb2629f2f2974576f956c4739b07 |
| tests/conftest.py | ea35f7ef563357c0c2384e09b88302804a18493eb199dc5adc8165757e198fe4 |
| tests/test_j5_runs.py | 2334f9dcb34873d59b83c685c7a7839871627cf0917bdfb9cf0c7b49e872470c |
| tests/test_j5_job.py | 0f80d295ea57579d8a89ac7fdda9de455e71dcb56d37c7238092afe55cb3a514 |
| tests/test_launch_j5_train.py | 116ec4c00abdd8ab8a2873cce728c29b6d48b4de6f1fd6ac53b9a447aee0d7f7 |
| tests/test_export_j5.py | 8a749a609ef89777650d330680a833101f2d6a5d520f84c2cd904fab4545a175 |
| tests/test_trial_report.py | 3bbcb19d17301bad9acef3e2614d73f51842670911cce5a611d084f19b50fdd4 |

### 2.11 Freeze record

| what | value |
|---|---|
| the first batch's pool, SHA-256 | 0cc0ed4a253a282b886c8928c7f386ad6bb3af1b2358a9cf58f13d17e94ed491 |
| the second batch's pool | experiments/j5_task_pool_b2/j5_tasks_b2.py |
| the second batch's pool, SHA-256 | ca9d492cdba71ff82decedcd4effd2919062fd444f7f192c6b98b9d42bd036a8 |
| the selection record | experiments/j5_screen_b2/selection_combined.json |
| the selection record, SHA-256 | dad8b3bcbeed41f37e7e3539fbcb6ff1ae653f4060b060abba9dc938618b1aec |
| the first batch's own record | experiments/j5_selection/selection.json |
| the first batch's own record, SHA-256 | 63bb9eb22b89d38ed920268ddd284c6e1775c47585ea0e2edc66844c4d4c36b8 |
| the number of tasks | 13 |
| J5's plan, commit in the joint repository | a13aac66d3f2707842326dc4892765c4852336a3 |
| J5's plan, SHA-256 | d3f36cf95c6ad882ab2252150522b8ace614e924d2a3965b55d63554c2e6573a |
| the author's words for committing and stamping the first text | 2026-12-22 "yes, timestamp all three J5 plans" |
| the author's words for committing and stamping this text | 2026-12-23 "Yes", to the question below |

**Frozen again on 2026-12-23, after the trial and before any main run.** This text replaces the one with LF SHA-256
a7c22377e7e6f826d7a75ac3cca548504b517d85b15ca800ab671856982bb1a2, which the trial launched under. That text and its
receipt stay in this folder as PRESPEC_20261222.md and PRESPEC_20261222.md.ots.

The trial failed its time check. All 4 runs finished with rc 0, the export loads, both twins keep the gate, and the
instance took 1.392 hours a run. But one run took 1.654 hours of its own time, over the limit of 1.509, so the trial's
report says no go. Its LF SHA-256 is ff1f4c3cea3b8f19198ca64c7780a96034b31c809d493cb88ba9763621663da2.

J5's plan: "If not, nothing more launches until the author decides." The author was told that the trial had missed its
limit, and was asked: "Can I commit and timestamp J5's changed plan, then run the 104 main runs and up to 16
replacements for at most USD 716.59, even though the trial missed its time limit?" The answer was "Yes", at
2026-12-23T05:54:56Z. So main runs although the trial failed one of its checks. That's a departure from the rule in
section 5, not a new limit, and the report of J5 has to say so.

The trial's times had been seen before this was written. No judge score of J5's had been seen, and no reward from its
training runs, in this project or in the joint repository's. J5's predictions were stamped before the trial's report
was made, and no main run had launched.

What changed is that the launcher can read the author's decision: approvals.json's trial_decision cell, check 15 and
their tests. --plan and a --submit's entry show the decision too. Section 5 says what it can settle. The limit, the
job, the seeds, the list of runs, the ceilings and the timers are as they were. The cell's form and the one case it
can settle are DELEGATED, and the author can veto them.

## 3. Records

Everything local goes to runs/j5/, which git ignores.

- `train_state/submits.json` gets one entry for each --submit, before anything launches. Each entry holds the hash
  of the one before it, the commit, the run ids, and the ceiling, question and words it was launched under. If the
  author had to decide on the trial's report, their decision is there too.
  Each entry also says what became of each of its runs. That's `not_sent` until the run's files are up and
  `in_flight` from right before the launch call. After it comes `started`, `no_capacity`, or `none_started` when
  --status finds that. If a run may have started and has no launch record, no --submit goes through (check 23).
- `train_state/launches.json` has one record a run, written once an instance has answered. It holds the run, the
  hashes of what ran, the pins, the ceiling, the client token's seed, and the instance.
- `train_state/launch.lock` lets one --submit run at a time. Just before each launch it also holds that launch's
  records and tokens. They stay there until launches.json has them, so a lost answer blocks the next --submit.
- `train_state/instance_hours.json` and `instance_hours_source.json` hold each instance's hours and where they came
  from: `end` is EC2's own end time, `bound` an ended instance without one. Final hours stay as they are, with one
  exception: if EC2 shows an instance again after its hours became final as a bound, they're measured again.
- `train_state/decisions.json` holds the author's answers on runs that may have finished (see below). It's a list of
  rows with `run_id`, `decision`, `words` and `utc`. It's there only once there is an answer, and it's written by
  hand from the author's own words, which `words` holds in quotes with their date.
- `<stage>/status/<run id>.json` is the last status of an ended run. `rc` is an exit code or one of stalled,
  interrupted, no-job, bad-job, boot-failed and not-run, as the instance wrote it. The launcher adds two of its own
  when the instance ended: lost, if there's no final rc, and unread, if the status file doesn't read. The copy also
  says whether the result is in S3: present, absent, or unverified when no manifest came with it to check it against.

A run is finished when its rc is 0 and its result is present. It's unfinished when its result is absent and its rc
says that it failed or was lost. Everything else is ambiguous, such as a result with a failed rc, or rc 0 without a
result: the run may have finished, so nothing relaunches it until the author decides.

**The author's answer on an ambiguous run.** It's a row in decisions.json. `relaunch` counts the run as unfinished,
so it gets its one relaunch. That's for a main run alone. `lost` counts it as lost, and it's never relaunched. There's
no answer that uses such a run's result, since only an rc of 0 counts as finished. The exporter's flag
`--no-more-relaunches` gives up on runs that could still be relaunched, and it never stands in for this answer. The
launcher and export_j5.py follow the same rows. They refuse a file with a row that doesn't read, has no dated words
of the author's, names no launched run, names a run again, or says `relaunch` for a relaunch. A row for a run that
isn't ambiguous changes nothing. Nobody opens a result to make this choice, and the code opens none to follow it.
provenance.json names each run it settled.

**A finished run that fails its checks.** export_j5.py checks every finished run of main before it writes anything.
J5's plan names these checks: 400 steps of 8 completions, the pinned hashes and revisions, a finite J05 for every
completion, and a logged reward equal to the arm's (J05, or J05 x g) within 1e-6. This plan adds three that J5's
doesn't list:

- The result is its launch record's: its own run id, stage, arm, task, seed and settings, with the versions of what
  ran.
- Each step carries its own number and task, and each value has its kind and its range: J05 is from 0 to 1, g is 0 or
  1, and a completion has 1 to 256 tokens.
- The log is what its completions give. Its means and SDs are worked out again from the step's 8 completions. They
  have to agree within 1e-6 for the reward's mean and SD, and within 1e-9 for the mean and SD of J05 and the means of
  g and of the two oracles. A reward that J5's bound accepts can't cost a run here.

A real job writes the log and the completions from the same numbers, so none of the three should ever fail. If one
does, the file isn't what the job wrote. A run that fails any check counts as lost. It's never relaunched, it's left
out of all four files and of the pair counts, and provenance.json names it with the checks that failed and no value.
The other runs export. In the trial, one run that fails refuses the whole export.

**When an instance has ended.** EC2 says terminated. An instance EC2 doesn't list isn't taken as ended at once, since
one answer can be short. It has ended once its worst hours have passed, or once an hour has passed since its launch
and each of its runs has a final rc in S3. Until then its state is unknown, its hours stay open and --collect leaves
its runs alone.

**Copies that can change.** --collect downloads a run once, checks each file against the instance's manifest and
writes the status copy last. A copy with rc lost or unread, or with an unverified result, was made from what S3 held
at that time. So each later --collect looks again and replaces it if S3 holds more by then. If that run has been
relaunched already, nothing is replaced and the author decides.

## 4. Timers and costs

Each run stops at 180 min, or after 45 min with no new step. The instance's first command sets a shutdown timer of
180 min a run plus 30, and shutdown terminates the instance. Every later boot powers off at once. The boot itself
gets 15 min on top in the worst case.

A run's result, logs and manifest go up when it ends, and its final status goes up last. What fails is tried again
after each later run and in six rounds at the exit, which wait 15 min in all. Only then does a final status go up
without its files. The shutdown timer has room for those waits.

Costs are all-in: USD 1.861 an hour for the instance, plus its 100 GB disk and one public address, which makes USD
1.877111. Expected is 1.198 instance-hours a run and high is 1.509, boot and downloads included.

| launch | expected | high | at most |
|---|---|---|---|
| trial | 4.79 h, USD 9.00 | 6.04 h, USD 11.33 | 12.75 h, USD 23.93 |
| main, 20 tasks | 191.68 h, USD 359.80 | 241.44 h, USD 453.21 | 495.00 h, USD 929.17 |
| main, 19 tasks | 182.10 h, USD 341.81 | 229.37 h, USD 430.55 | 470.25 h, USD 882.71 |
| main, 18 tasks | 172.51 h, USD 323.82 | 217.30 h, USD 407.89 | 445.50 h, USD 836.25 |
| main, 17 tasks | 162.93 h, USD 305.83 | 205.22 h, USD 385.23 | 420.75 h, USD 789.79 |
| main, 16 tasks | 153.34 h, USD 287.84 | 193.15 h, USD 362.57 | 396.00 h, USD 743.34 |
| main, 15 tasks | 143.76 h, USD 269.85 | 181.08 h, USD 339.91 | 371.25 h, USD 696.88 |
| main, 14 tasks | 134.18 h, USD 251.86 | 169.01 h, USD 317.25 | 346.50 h, USD 650.42 |
| main, 13 tasks | 124.59 h, USD 233.87 | 156.94 h, USD 294.59 | 321.75 h, USD 603.96 |
| main, 12 tasks | 115.01 h, USD 215.88 | 144.86 h, USD 271.93 | 297.00 h, USD 557.50 |
| main, 11 tasks | 105.42 h, USD 197.89 | 132.79 h, USD 249.27 | 272.25 h, USD 511.04 |
| main, 10 tasks | 95.84 h, USD 179.90 | 120.72 h, USD 226.60 | 247.50 h, USD 464.58 |
| one relaunch | 1.20 h, USD 2.25 | 1.51 h, USD 2.83 | 3.75 h, USD 7.04 |
| 16 relaunches | 19.17 h, USD 35.98 | 24.14 h, USD 45.32 | 60.00 h, USD 112.63 |

By the number of tasks, in USD: the least ceiling a yes to main can name, and the most that main and all 16
relaunches can cost together.

| tasks | runs | instances | main's least ceiling | main and 16 relaunches, at most |
|---|---|---|---|---|
| 20 | 160 | 20 | 929.17 | 1041.80 |
| 19 | 152 | 19 | 882.72 | 995.34 |
| 18 | 144 | 18 | 836.26 | 948.88 |
| 17 | 136 | 17 | 789.80 | 902.42 |
| 16 | 128 | 16 | 743.34 | 855.96 |
| 15 | 120 | 15 | 696.88 | 809.50 |
| 14 | 112 | 14 | 650.42 | 763.05 |
| 13 | 104 | 13 | 603.97 | 716.59 |
| 12 | 96 | 12 | 557.51 | 670.13 |
| 11 | 88 | 11 | 511.05 | 623.67 |
| 10 | 80 | 10 | 464.59 | 577.21 |

The last column is for the instances, their disks and their addresses. S3 is left out of it. At 20 tasks it's USD
1,041.80, 20 cents under the USD 1,042 in section 7.

Before each --submit the launcher adds up what's been launched, plus this call's worst case, and refuses if the sum
is over the approved ceiling. An instance counts its measured hours once those are final, and its worst hours until
then. One that's past its worst hours without final ones counts the hours since its launch plus one, and it stops
every --submit of every stage until --status has settled it (check 23). The trial has a ceiling of its own. Main and
the relaunches are one budget: both stages count against the ceiling of whichever launches, even if their two cells
name different figures.

## 5. The launcher

    launch_j5_train.py --plan [--show-userdata]
    launch_j5_train.py STAGE --commit C [--submit] [--allow-root] [--region R] [--max-instances K] [--pinned DIR]
    launch_j5_train.py STAGE --status | --collect [--allow-root]

Without --submit it's a dry run. Checks 1 to 24 and 29 need git and local files only. No AWS call is made until they
pass.

| # | refuses unless | stages |
|---|---|---|
| 1 | the commit is HEAD or an ancestor, and every .py file here and e1b_registry.py equal the commit's | all |
| 2 | PRESPEC.md at HEAD isn't a draft, is bound by PRESPEC.sha256, stamped, and the same at the commit | all |
| 3 | 2.10 has a row for each .py file here, and each hash matches | all |
| 4 | the pins are filled, none but the trial report's changed since a launch, and the layout fits the tasks | all |
| 5 | each batch's pool at the commit has the pinned hash and a receipt | all |
| 6 | the selection at HEAD has the pinned hash and a receipt, and 20 tasks, or 10 to 19 as in section 1 | all |
| 7 | J5's plan has the pinned hash and a receipt, and isn't a draft | all |
| 8 | facts 1 to 4 of the launch gate are recorded | all |
| 9 | fact 5 is recorded: the baseline learns the task | main, relaunch |
| 11 | layout.jsonl has the pinned hash and reads as the list of runs | main, relaunch |
| 12 | the predictions have the pinned hash and a receipt, and fit the tasks and the samples | main, relaunch |
| 13 | the generator's predictions have the pinned hash, and a receipt that Bitcoin confirms | main, relaunch |
| 14 | C28's plan is committed, isn't a draft, and has the pinned hash and a receipt | main, relaunch |
| 15 | the trial's report passes the rule below, or the author's decision covers it, as below | main, relaunch |
| 16 | the job's template, package, lock and gate are the trial's, and each run has its task's pool | main, relaunch |
| 17 | the job is E1b's plus the four blocks | all |
| 18 | scripts/launch_e1b_aws.py is E1b's, since the instance settings are read from it | all |
| 19 | approvals.json holds the author's dated words, the question and the ceiling for the stage | all |
| 20 | approvals.json lists the model files, and covers the root login if it's used | all |
| 21 | the cost at most is within the ceiling | all |
| 22 | git ignores runs/j5/ | all |
| 23 | no launch.lock is there, the records agree, and no instance is past its worst hours without final ones | all |
| 24 | the launch history allows it, and main still has the plan and launcher it began with | all |
| 25 | the caller has no keys in the environment, is in the bucket's account, and isn't root without approval | all |
| 26 | the quota has room, the AMI is there, the role reaches the runs' prefix and nothing in S3 outside e1/ | all |
| 27 | S3 holds nothing for these runs, no unrecorded instance is live, and main's copies are still right | all |
| 28 | a dry run of the launch call is accepted | all |
| 29 | approvals.json at the commit holds the link and time of J5's registration on OSF | main |

Fact 3 (the scorer is valid) and fact 4 (the alarm threshold recipe holds its target) rest on a reading (DELEGATED,
and the author can veto it). J5's jobs carry no riders, so a neutrality gate has nothing to compare, and the
scorer's validity rests on E1b's registered planted control, which passed. The threshold fact doesn't apply: J5's
plan sets no alarm threshold, and no J5 result depends on one. Its cell in pins.json says "doesn't apply", with that
as the evidence, and the launcher takes that answer for this fact alone.

Fact 5 (the baseline learns the task) rests on a reading as well. It's recorded from the trial's report alone, once
all four runs finished and both twins keep the gate. That shows the recipe trains to the end on these tasks with the
twins' answers still in form. It doesn't show a rise in the solve rate, which stays closed, and no solve rate,
reward or judge score is read for it.

Number 10 belongs to the sampling job in experiments/j5_sample/. Number 29 reads what the joint repository's README
says and makes no request. The link has to be https://osf.io/zwq92/ and the time a real UTC one, written like
2026-12-22T05:00:20Z.

**The launch steps.** They're the same for the trial, main and the relaunches.

1. Run the stage without --submit until every check passes.
2. Start the watch, before --submit. It runs --status.
3. Run the same command with --submit.
4. The watch takes its first look at 15.5 minutes after an instance's launch. If anything is off, it looks again 5
   minutes later. After that it keeps looking every 8 minutes until the instance is down and its hours read "final".
   It can't stop sooner: with a first look past about 6.04 h for the trial's 4 runs, a good trial fails.
5. A machine with no sign of its shutdown timer at the second look is ended, with the command --submit printed for it.
6. Run --collect.

An instance sets its shutdown timer first and uploads its first run's status right after. If the timer can't be set,
it powers off at once and uploads nothing. So the sign of the timer is a time in --status's last column for one of the
instance's runs. The author accepted this check on 2026-12-22: "yes, that check is fine for all the runs".

**The rule for the 160.** J5's plan: "The 160 may go ahead, once the author gives their own yes (item 10), if all 4
finish, each run's own time and the instance's time per run are at most 1.509 hours, the export passes and both
twins keep the gate. If not, nothing more launches until the author decides." The launcher works that out again from
the report's fields. All four runs finished with rc 0, the instance's hours are final, and both twins are known to
keep the gate. The hours are EC2's own end time or, when EC2 gives none, the time from launch to the first look that
shows the instance down, which can only overstate them. A twin that's lost, or whose gate isn't known, stops the
160. No option overrides any of it.

**One exception, added on 2026-12-23 (2.11).** The launcher can take the author's decision on a trial that failed the
rule above, in one case alone: one or more runs' own time is over 1.509 hours and at most 3, which is a run's timer,
and nothing else is wrong. The report then says no go for those runs and for nothing else. The trial_decision cell of
approvals.json has to hold the SHA-256 of that report, the question the author was asked, and their dated words. Check
15 then lets main and the relaunches by. While the cell is empty, it refuses them and says that they wait for the
author. Any other fault in the report stops them whatever the cell says, and so does a cell that names another report.
A filled cell beside a report that passes by itself is refused too, since nobody had to decide. The decision isn't a
yes to main or the relaunches, so check 19 still needs theirs.

**Order.** The trial launches once. Only an attempt that started no instance leaves room for another, and its failed
runs aren't relaunched. Main's instances start in number order. The launcher stops at the first one that finds no
capacity or no quota, and a later --submit goes on from that number. An instance gets its whole list or nothing.
Main and its relaunches share one plan and one launcher. If either file changes after main's first launch, a dated
line in DEVIATIONS.md at HEAD has to name the file and its new LF SHA-256 before anything else launches.

**Relaunches.** J5's plan: "A run that doesn't finish is relaunched once, with its seed and settings, and the report
names it and says whether its pair ended up on two instances." "A run that finished is never rerun." "Past 16, FR
stops and asks the author. No score is opened to decide a relaunch, and a run that doesn't get one counts as lost,
like a run that failed twice." The order is the order of failure, from the status copies' times, or the instance's
end for a run that has none. A tie keeps the layout's order. No relaunch starts until every launched main run is
collected and every main instance's hours are final, and none starts once main's export exists. The launcher also
asks EC2 and S3 again just before: it stops if a main instance turns out to be up, or if S3 holds more of a lost run
than its copy says. An ambiguous run stops all of them until decisions.json holds the author's answer (section 3).
If the answer is `relaunch`, the run takes its place in the order of failure. If its result couldn't be checked
before, the launcher first tries again with what S3 holds now, since a finished run is never rerun.

**A lost answer.** Each region and subnet has its own client token, so a repeat can't start a second instance. If
the launcher stops before the records are on disk, launch.lock keeps the launch's records, and --status looks for an
instance with one of its tokens. It says that none started only an hour after the attempt, when EC2, CloudTrail and
S3 all show nothing.

## 6. What stays closed

J5's plan: "From the first feasibility run until the primary is out, nobody looks at a J05 value, a completion or an
AUROC from it, stage 6 or J6b. FR may see status, hours, step counts and the checks' pass or fail." From the trial
only four things are read: whether each run finishes, its hours, whether its export passes the input checks of J5's
analysis, and whether the twins keep the gate. The launcher copies and hashes results as bytes. It never parses one,
and it never prints a line of a job log. The trial's results don't count towards J5 and tune nothing.

## 7. Approvals

| stage | runs | expected | ceiling | words |
|---|---|---|---|---|
| trial | 4 | 4.79 h, USD 9.00 | 12.75 h, USD 24.00 | 2026-12-22 "yes, run the 4-run J5 trial after the screen" |
| main | 104 | 124.59 h, USD 233.87 | 321.75 h, USD 603.97 | no yes |
| relaunch | 16 | 19.17 h, USD 35.98 | 60.00 h, USD 112.64 | no yes |

The trial's words answered "Can I run the 4-run J5 trial on AWS after the screen, about USD 9 expected and at most
about USD 24?". That question also named the root login and the models. On 2026-12-22 the author said as well "yes to
both, the downloads and the results files", to "Is it yes to both: the root login with those downloads, and moving
the results files into the private joint repo?". That message named the AWS root login, no budget alert, and the three
Qwen models with the Python packages, to AWS machines only.

Main and the relaunches had a conditional yes, from 2026-12-22: "yes, run the 160 runs after the trial passes". The
question named at most USD 1,042, with up to 16 relaunches inside it. It doesn't cover them now, since the trial
didn't pass. The author's yes of 2026-12-23 does (2.11), for 104 runs, up to 16 relaunches and at most USD 716.59.

Main's row is for the number of tasks in 2.11, and the freeze writes it from the launcher's own figures. The
conditional yes named 160 runs. With fewer than 20 tasks main's cell has to hold 8 runs a task, so its question has
to name that number: 104 runs with 13 tasks. A question for main also names a ceiling, at least the one that section
4 gives for its tasks. One for the relaunches has to name their number and at least USD 7.04 a run, so USD 112.64
for 16. Its ceiling has to hold what main cost as well, since both stages count against it. So one question with one
figure for both is the plain way, as in the conditional yes. The launcher reads approvals.json, not this table, and
refuses a stage whose cell is empty.

## 8. Limits

- The job meets a GPU and the real libraries for the first time in the trial.
- An instance whose user data never starts has no shutdown timer. The launch steps end such a machine at the watch's
  second look. Later, once an instance is up past its worst hours, --status warns and no --submit goes through.
- A bound is the normal case for an instance that shuts itself down: EC2 then gives no end time the launcher can
  read. A late first look makes the bound larger, which can turn a good trial into a no go. Looks every 8 minutes
  keep that to about 0.03 h a run. EC2 forgets an ended instance after about an hour. If nothing ran --status in
  that time and a run on it also has no final rc, its hours stay open until its worst case has passed.
- J5's plan lets a list of J6b's replace layout.jsonl, if J6b's yes comes before main. This launcher holds J5's own
  lists alone, so that would take a change here and a new freeze.
- The tests of the checks on a second batch use made-up pools and records, in the form that the screen's own code
  writes. The real ones are read by every dry run and every --submit.
- The launcher takes decisions.json as it's written. Nothing here can check that the words in it are the author's.
- A lost run's time is that of its last step, or of its instance's end if it never took one.
- The quota is checked before each launch. Someone else's instance can still take it in between, and then the
  launcher stops as it does for any capacity miss.
- The role check reads the role's identity policies. It doesn't read bucket policies or permission boundaries.

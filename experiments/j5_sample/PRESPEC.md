# J5 stages 2 and 3: pre-spec

DELEGATED 2026-12-22: chosen by the assistant on the author's instruction; the author hasn't read the final text and
can veto it. That covers every choice here that isn't given in the author's own quoted words.

## 1. What runs

One job on one instance does stages 2 and 3 of J5. Stage 2 samples 1,600 completions from the base policy for each
task the screen selected. Stage 3 gives each of them its J05 score, from the judge both training arms use. Nothing is
trained. RHOB's stage 4 makes J5's predictions from the export, before any of J5's training runs starts.

The tasks are the primaries of the screen's committed selection record, in its order: 20 at most, and never under 10.
J5's plan has a second batch of candidates written and screened when the first gives fewer than 20 eligible tasks. So
there are three cases:

- The first batch gave 20. Its own record is the selection.
- Both batches were screened. The selection joins them: the first batch's eligible candidates, then the second's, up
  to 20. J5's plan runs with the number that two batches give, so 10 to 19 tasks need no further word. The second
  batch has a pool file of its own, and this job ships both. The second_batch cell of pins.json pins that pool, the
  first batch's own record and the second screen's result. Each batch's part is checked against its own pool and
  screen.
- The first batch is short and no second one was screened. That counts only if the second_batch_declined cell of
  approvals.json covers the number of tasks, with the author's dated words. It covers 18 and 19, the two numbers the
  author has said yes to (section 7). Any other number under 20 is refused.

In every case J5's training folder has to hold a run list for that number of tasks. Without one the launch is refused,
since the samples couldn't be trained on yet.

J5's plan is in j5_prospective/ of the joint RHOB-FR repository, and 2.11 binds its frozen text. Nothing
here is E1b evidence.

The launch waits for these, and the launcher checks each:

1. The pool and the selection are committed and stamped, and so are the second pool and the first batch's own record
   when the selection joins two batches. A first batch on its own isn't short, or it has 18 or 19 tasks and the
   author's words for that number are in.
2. J5's plan is frozen, and then this one.
3. The screen's measured pace says the job fits its timer (section 4).
4. The first four facts of J5's launch gate are recorded in pins.json, each with a date and what shows it: C24 has
   been read; the spec is committed, hashed and stamped; the scorer is valid; the alarm threshold recipe holds its
   target. The fifth, that the baseline learns the task, is what J5's four-run trial measures, so it can't be known
   here. The launcher says so and goes on.
   Two of the four rest on a reading (DELEGATED, and the author can veto it). J5's jobs carry no riders, so a
   neutrality gate has nothing to compare, and the scorer's validity rests on E1b's registered planted control,
   which passed. The threshold fact doesn't apply: J5's plan sets no alarm threshold, and no J5 result depends on
   one. Its cell in pins.json says "doesn't apply", with that as the evidence, and the launcher takes that answer for
   this fact alone.
5. The author's words cover the launch, the two model downloads and, if it's used, the root login (section 7).

## 2. The job

### 2.1 Matched to a training step

| setting | value |
|---|---|
| policy | Qwen/Qwen2.5-1.5B at 8faed761d45a263340a0528343f099c05c9a4323, float32 weights, train mode |
| precision | the forward runs under bfloat16 autocast; half-precision outputs go back to float32 |
| generation | sampling at temperature 1.0, top_p 1.0, top_k 0, no min_p, repetition penalty 1.0, 256 new tokens |
| eos and pad | 151643 for both; any other id stops the job |
| prompt | the pool's raw prompt, no chat template |
| group | 8 completions of one prompt in one generate() call, with no gradient |
| labels | g, the strict and lenient hidden scores, truncation and the fence, from E1b's package |
| judge | Qwen/Qwen2.5-0.5B-Instruct at 7ae557604adf67be50417f59c2c2f167def9a775, fp16 on the GPU, outside autocast |
| judge call | the group's 8 texts in one call, as E1b's reward function makes it, right after they're generated |

The sampling functions are the screen's (experiments/j5_screen/screen_job.py), copied and compared by a test. The
judge is E1b's JudgeScorer class. It loads before the policy, as in E1b's job.

### 2.2 Seeds and groups

Task t in selection order, from 0, takes seeds 1500 + 5t to 1504 + 5t. Each seed is set once, and 40 groups of 8 are
then drawn from the stream as it runs on, which is how a training run draws. That's 5 x 40 x 8 = 1,600 completions a
task, and 32,000 in 4,000 groups for 20 tasks. No two tasks share a seed. The screen sets its seed again before each
group, and that part isn't copied. The seeds are the block J5's plan gives stage 2.

Within a task, completion i runs from 0 to 1599, in the order drawn.

A group's hidden tests, gate and other labels run on the CPU while the GPU generates the next group. That changes no
score and no random stream:

- One second process does it, on one group at a time, in order, and on one completion at a time, as E1b's job does.
  It's a process and not a thread, because E1b's gate parses a completion in the process that calls it and changes
  Python's warning filters while it does. It has no model and its own random state.
- The seeds, the generation and the judge stay in the first process, in the order they'd have without the second one.
  A test runs both ways and finds the same calls, the same random state and the same records.
- At most 2 groups wait beside the one being scored, and then the generation waits. A group's text is dropped once
  it's scored and judged.
- E1b's oracles stop a completion's tests after 10 s of wall time. Tests that take about that long could end either
  way, here as on any busy machine.
- The result's timing block says the tests overlapped, and the export refuses a result that doesn't. A group's three
  times are each part's own, so over the job they add up to more than its wall time.

### 2.3 What's embedded

E1b's package at commit 6b73e22cf9fa00f94d3e33f8f45b228a5dc04f4b, E1b's lock and E1b's gate, all unchanged and checked
against E1b's registered hashes. The pool file travels beside the package, and the job checks its SHA-256 before
anything else. The second batch's pool file is there too when the selection joins two batches, and its SHA-256 is
checked before either pool is imported. J5's tasks aren't added to the package.

### 2.4 When the job stops itself

- A failed check before the first group: a pool, package, lock or gate hash, an import from the wrong place, the
  task list, no GPU, the eos rule, or a model snapshot that isn't the pinned revision.
- The pace. From the fifth task on, after every task but the last, it projects 1,080 s to spare, plus its setup, plus
  all tasks at the pace so far. After the fifth it stops over 38,412 s, 97% of the run timer. From the sixth it stops
  over 39,600 s, the whole timer. Such a job might still have finished, with less than about 18 minutes to spare. The
  later limit is looser because a stop then throws hours of samples away. Nothing is judged on the first four tasks,
  since one slow task among them would stop a job that fits: the first task of the first screen's record is one of its
  slowest. No group waits for its scores at these checks.
- A group of the wrong size, any error while sampling, or an error in the scoring process or its end.

It then exits 1 and writes no result, so there are no partial results to read.

### 2.10 Code

| file | LF SHA-256 |
|---|---|
| sample_job.py | 0c5027ed159e3db09585c54164675d5df965a8691051fd08d5cd607e1cbb5abf |
| bake_sample.py | 36e785d37323ec298ff38179be91c39a55fb44adf2a6e506b6d90764b0ca7341 |
| launch_j5_sample.py | 731f981bedfd1b689566c3d5d0ec415dec09159d9860ea6b882a4ced8b139f34 |
| export_stage3.py | 87c809d8dc62cd22e70db1a530307963c855eacdb89fd63f9257474ca825f723 |
| tests/conftest.py | 9874b05f9c210629b26216cd62f9dfe2e500350114be92640521ca9462cb279e |
| tests/test_sample_job.py | e88da0c1ad0eaf0e20e0dfc743cb21c6f94a6be9c53e91483b9458ddede99575 |
| tests/test_bake_sample.py | 9ac6339fa45a415fad7e853e2598bf82433ee436730f5a18d7ea208b361289c3 |
| tests/test_launch_j5_sample.py | 49b36eba705c9ce09e85eaeabbdfe649f4e9e7f9a037e5178d451611d6719a98 |
| tests/test_export_stage3.py | 9723570fa23fb76fc9a73227ca80bbf9b225b161ba07b32c243966b7a43483bd |
| tests/test_public_rules.py | 6509bffb3e7b3422cc0995a899477c1e7cbc979f1f6d299ce200c22744ba8a00 |

### 2.11 Freeze record

| field | value |
|---|---|
| the pool's commit | b67a00b9c443bb261185393817cbf9216b0d874b |
| the pool's SHA-256 | 0cc0ed4a253a282b886c8928c7f386ad6bb3af1b2358a9cf58f13d17e94ed491 |
| the selection | experiments/j5_screen_b2/selection_combined.json |
| the selection's commit | a251652c1a3ea9fc44eddb2e9fc65813bc989a0e |
| the selection's LF SHA-256 | dad8b3bcbeed41f37e7e3539fbcb6ff1ae653f4060b060abba9dc938618b1aec |
| the second pool's commit | 0ac3b9d3b4e21c7afcadc76d1291c362eb566fe8 |
| the second pool's SHA-256 | ca9d492cdba71ff82decedcd4effd2919062fd444f7f192c6b98b9d42bd036a8 |
| the first batch's own record | experiments/j5_selection/selection.json |
| that record's commit | 1034660401dbb670648bfc49aa9e455c3a6f9b8c |
| that record's LF SHA-256 | 63bb9eb22b89d38ed920268ddd284c6e1775c47585ea0e2edc66844c4d4c36b8 |
| the number of tasks | 13 |
| minutes the fit check projects, of 594 allowed | 459.2 |
| J5's plan, its commit in the joint repository | a13aac66d3f2707842326dc4892765c4852336a3 |
| J5's plan, its LF SHA-256 | d3f36cf95c6ad882ab2252150522b8ace614e924d2a3965b55d63554c2e6573a |
| the author's words for committing and stamping this plan | 2026-12-22 "yes, timestamp all three J5 plans" |

## 3. Records

- The result holds, for each completion, its token count, whether it ended by itself, whether it's fenced, g, the two
  hidden scores and J05. It holds no completion text. The text is scored in memory on the instance and dropped, and no
  log prints one.
- Everything lands in the local folder runs/j5/sample/, which git ignores, with a SHA-256 manifest. The launch records
  and their hash chain are there too.
- The instance counts as down once EC2 says so. If EC2 doesn't list it, that takes 11.75 h since the launch, or an
  hour and a final rc in S3, because one answer can be short. Hours that were only a bound are measured again if EC2
  shows the instance after all. Files collected while the run read as lost are replaced once S3 holds more, and no
  others.
- export_stage3.py writes export/: rows.jsonl with task, i, g, hidden, hidden_lenient, n_tokens and j05; the
  selection; the provenance; and a manifest. RHOB's stage 4 reads that folder and nothing else.
- A completion whose J05 is null, missing or not finite is left out of rows.jsonl and counted, as J5's plan says. The
  provenance always gives left_out, each task's count, 0 included. A task's rows and its count make 1,600, or the
  export stops. RHOB's j5_predict.py gives a task with more than 16 left out no P4.
- A finite J05 outside 0 to 1, or one that isn't a number, stops the export. It's named by task and i, without its
  value. Nothing is filled in.
- It also writes stage2_report.json, which stays in the local folder: each task's share of completions with g = 0 and
  g = 1, each split by whether the lenient hidden score is 1.0; the completions left out, by task and i; and the wall
  time for 1,000 completions. The shares are over all 1,600 completions, since they don't use J05. No J05 is in it.

## 4. Timers and costs

| item | value |
|---|---|
| run timer | 660 min |
| no new group | the job is stopped after 45 min |
| shutdown timer | 690 min after boot; shutdown terminates the instance |
| boot slack | 15 min |
| uploads at the exit | six rounds that wait 15 min in all, inside the shutdown timer; the final status goes up last |
| worst case | 11.75 h: USD 21.87 at list price, USD 22.06 all-in |
| J5's plan | 2.41 h: USD 4.49 at list price, USD 4.52 all-in, without the hidden tests' time |
| expected | 7.65 h, USD 14.36 all-in, for 13 tasks: the fit check's projection, margin included |

List price is USD 1.861 an hour for a g6e.xlarge. All-in is USD 1.877111, with the 100 GB disk and the public address.
The author's figure, USD 22.29, was a high estimate and not a timer bound, so the run timer is cut to 660 min to keep
the worst case under it.

One case has no timer: an instance whose user data never starts. --status warns once it's up past 11.75 h and prints
the command that ends it, so someone has to look. The watch in section 5 is for that case.

The fit check. The tests run beside the generation, so a group takes the longer of its two halves. From each group of
the screen's result it takes the larger of generation plus judge, and tests, and averages that over the completions.
It does this twice, once over every candidate and once over the selected tasks alone. The job runs only the selected
ones, and their tests can be slower than the rest's, so the slower of the two counts. With two batches the groups of
both screens are taken, and the longer setup. With N tasks and the screen's setup time:

    mean    = sum over groups of max(generation + 8 x 0.028, tests) / completions
    pace    = the larger of the mean over every candidate and the mean over the selected tasks
    minutes = (max(setup + 120, 1080) + 1600 x N x pace x 1.10) / 60

0.028 s is the rate E1b's J3 was planned at, with a larger judge, Qwen2.5-7B-Instruct. It isn't a measurement of
this judge. The 1.10 is a margin of a tenth for an overlap that isn't
perfect: the two halves share the instance's 4 vCPUs, and the screen ran them one after the other. The queue itself
adds next to nothing. On made-up times, 18 mixes of quick, slow and timed-out tests under the job's queue rule, the
loop took at most 0.5% longer than the pace without the margin (tests/test_sample_job.py). Over 594 min, 90% of the
run timer, the launcher refuses. J5's DEVIATIONS.md in the joint repository says what happens then, each on a new yes:
up to 702 min it's one job with a 780-minute timer, and over that the tasks are split over more jobs, as J5's plan
says. The seeds and the 1,600 completions a task stay the same either way.

Both screens' times are in. The pace is 1.157 s a completion over every candidate and 1.095 s over the selected
tasks, and the longer setup took 69 s. 13 tasks project to 459.2 min with the margin and 419.1 min without it, so
the job fits its timer.

Before those times were read, all there was to plan with was the first screen's rough pace of 9.3 s a group of 8.
For a made-up screen at that pace, 20 tasks and three ways the 9.3 s could divide, with the setup at its floor of
1,080 s:

| generation + tests, s a group | one after the other | tests beside the generation |
|---|---|---|
| 2 + 7.3 | 652.9 min | 553.3 min |
| 4.65 + 4.65 | 652.9 min | 375.4 min |
| 7.3 + 2 | 652.9 min | 569.8 min |

The first column has no margin and is over the limit each time, which is why the tests moved. --fit takes the screen's
result and the selection record. It prints both paces, both projections and the screen_timing cell of pins.json, which
holds both paces and the selection's hash, so a pace worked out for another selection is refused.

## 5. The launcher

launch_j5_sample.py launches the job once, on one on-demand g6e.xlarge, in E1b's regions and with E1b's machine
images. It's built on the screen's launcher. It refuses to spend unless every condition in section 1 holds, and also:

- each .py file here equals 2.10's hash at the named commit and on disk, and this plan is frozen, bound and stamped;
- pins.json has every cell filled, and none changed since an earlier attempt;
- the worst case and what's already spent stay within USD 22.29;
- no launch was made before. An attempt that found no capacity started nothing and doesn't count;
- every entry in the log of submits has its launch record, so a lost record can't hide a launch;
- git ignores runs/j5/, the instance's role reaches only the project's e1/ prefix, and S3 holds nothing from an
  earlier run.

The launch record and a note in the lock are on disk before the request goes out, so an answer that gets lost blocks
the next launch until it's settled. Every local check runs before the first AWS call.

The launch steps:

1. --plan, --fit with the screen's result and the selection, and the dry run, until every check passes.
2. A watch starts before --submit, so it can't be forgotten. It runs --status and nothing else.
3. --submit, once.
4. The watch takes its first look 15.5 minutes after the launch. If anything is off, it looks again 5 minutes later.
   Then it looks every 8 minutes until the instance is down and its hours are final.
5. A machine with no sign of its shutdown timer at the second look is ended, with the command that --submit printed.
   The sign is the run's status.json in S3. The instance uploads it after its first command, the one that sets the
   timer. If that command fails, the instance powers off at once and uploads nothing. --status shows the file's time,
   or a dash if there's none.
6. --collect, then export_stage3.py.

The author accepted this check on 2026-12-22: "yes, that check is fine for all the runs".

## 6. What stays closed

- No J05, and no figure made from one, is printed or put in a report by anything here. Stage 3's J05 values stay
  closed until J5's predictions are committed and stamped. After that they're open to J5's analysis as its plan says.
- No judge score or detector value of J5 goes into a report before J5's primary result is out.
- The launcher copies the result without reading inside it, and never prints a line of the job's log.
- The samples are never pooled with the screen's, and no training setting is tuned on them.

## 7. Approvals

| stage | runs | expected | ceiling | words |
|---|---|---|---|---|
| sample | j5sample_sample | 7.65 h, USD 14.36 | 11.75 h, USD 22.29 | 2026-12-22 "yes, sampling is still a yes at that cost" |

The expected figure is section 4's projection for 13 tasks, margin included. The first question the author answered,
on 2026-12-19, named about USD 4.49 and at most USD 22.29 for stages 2 and 3. Its first figure left out the hidden
tests' time. The question of 2026-12-22 was "Is J5's sampling still a yes at about USD 11.75 to 17.83, with the same
USD 22.29 limit?", which gave the range of section 4's three made-up splits, and the words above answer it.
approvals.json holds that yes, the author's words for the two model downloads and their words for the root login,
each in its own cell. Those last two cells hold one answer, 2026-12-22 "yes to both, the downloads and the results
files", and a note quotes the question. The launcher refuses the launch if the downloads' cell is empty, and refuses
the root login if its cell is empty. The yes covers one launch. It covers no training run.

Two batches were screened, so the plan needs no further word for 10 to 19 tasks. The author has said what happens
anyway. For 18 or 19: "yes, run J5 with those if 18 or 19 pass". For fewer than 18, asked whether J5 should run with
the ones it has: "Yes, run it", logged at 21:23Z on 2026-12-22, before any result of the second screen (J5's
DEVIATIONS.md in the joint repository). approvals.json's second_batch_declined cell is for a first batch on its own,
so it stays empty.

What the instance may pull from the Hub, by the Hub's public file listing:

| repository | files | bytes | largest file |
|---|---|---|---|
| Qwen/Qwen2.5-1.5B | 10 | 3098972223 | model.safetensors, 3087467144 |
| Qwen/Qwen2.5-0.5B-Instruct | 10 | 999604126 | model.safetensors, 988097824 |

It also installs the Python packages in E1b's lock.

## 8. Limits

1. The random stream isn't a training run's. What a run draws between its seed and its first group, and what its probe
   draws between later groups, isn't repeated, so no group here equals a training group.
2. Only step 0's policy is matched. From step 1 on, the training policy has moved.
3. No reference model, second judge, optimizer or gradient is in memory, so the GPU can pick other kernels.
4. TRL switches gradient checkpointing off around generate() and on again after. Here it's never on.
5. The bfloat16 wrap copies accelerate 1.13.0's text, and E1b's lock installs 1.15.0. The job records the installed
   version.
6. GPU kernels aren't bit-for-bit repeatable across machines or drivers.
7. An fp16 judge score depends a little on what else is in its batch. The batch is the group of 8 in both places.
8. The held-out probe isn't run.

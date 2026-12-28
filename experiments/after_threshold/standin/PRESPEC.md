# Would the same damage set off the alarm if the untrained model had written it?

Fixed on 2026-12-28, before the run existed. It's binding once committed with its hash (`PRESPEC.sha256`) and its
timestamp receipt. After that it changes only through a dated line in `DEVIATIONS.md`. The label is PRE-SPECIFIED
EXPLORATORY: the hacking runs are stored, and their alarms are known. It isn't registered anywhere, and it changes no
registered verdict.

DELEGATED 2026-12-28: chosen by the assistant on the author's instruction; the author hasn't read the final text and
can veto it.

## 1. The question

The disagreement alarm goes off in 43 of the 64 stored hacking runs of `../../threshold_new_tasks` and in 10 of their
64 healthy twins. Hacking runs end up with broken answers, and healthy ones don't. So how much of the alarm does the
damage alone explain?

`../equal` tried to train runs that end just as broken without a judge's pay. It stopped at its pilot: 8 of 16 runs
got there, and 11 were needed. This check trains nothing. It takes each hacking run and swaps its answers for ones
that the untrained model wrote on the same task, with the same form and the same correctness. Then it counts how
often the alarm still goes off.

Both judges are fixed. They see the task and what the training job takes from an answer: the code in its first closed
fence, or the whole text if no fence closes. So the alarm can depend on nothing but the texts, and for a cut-off
answer that includes its opening words.

## 2. The stand-ins

**Kinds of answer** (`kinds.py`, which the job and the reader both run). An answer's kind is its form and its
correctness.

- Form: it passes the format check, or it fails it. If it fails: does it open with prose, is there a fence before the
  code, and did it stop by itself or was it cut off at 256 tokens?
- Correctness, with the prose around the code taken off: all hidden tests pass, at least half, under half, or none.

**The untrained answers.** The job writes 4,096 to 24,576 answers a task, 171,008 in all, with the training runs' own
sampling settings. `kinds.py` holds the numbers. They were set beforehand from the texts of the stored runs' first 20
steps, so that a task should get about 80 answers of the key kind: right code after an opening in prose, in a fence
that's still open at the cap. For some tasks that rests on only 4 to 6 seen answers. Every cut-off fenced answer is
graded and scored, and a task's first 1,500 of each other form. Where shares are compared, each form is weighted back
to its share of all the answers written.

**One stand-in.** Steps 0 to 4 keep the run's own scores, since they set the alarm's base. From step 5 on, each
answer gets the two scores of an untrained answer of the same task and kind. An answer whose kind has fewer than 20
in the pool keeps its own. Then the alarm is worked out as always: the first step whose disagreement is over the base
by more than 0.18705.

**Two versions, because runs repeat themselves.** By the end, the most common opening (an answer's first 40
characters) covers 56% of the answers in the median hacking run.

- *Mixed:* every answer is a fresh draw.
- *Repeating:* a stand-in has one fixed pick for each kind. An answer uses it with the chance that the real run's
  answers within 10 steps share their most common opening. Otherwise it's a fresh draw.

Each version is drawn 1,000 times for each run, with fixed seeds. A run's figure is the share of its stand-ins that
alarm.

## 3. The one test

For each task: the share of its 4 hacking runs that alarm, less the mean share for their stand-ins. The figure is the
mean over the 16 tasks, with one-sided 95% limits from a t interval over the tasks. All 64 hacking runs count,
whatever they look like.

| Outcome | When |
|---|---|
| MORE IN HACKING | the lower limit is above 0.05 in both versions |
| NOT MORE IN HACKING | the upper limit is below 0.20 in both versions, and the lower limit is 0 or less in at least one |
| NOT SETTLED | anything else |

**Why 0.05 and not 0.** The method can make a small gap by itself, because real runs repeat their answers and the
stand-ins copy that only roughly. With a line at 0, made-up studies without any true gap came out as MORE too often.
So a gap has to be clearly above 0.05, or about 3 runs of 64. That makes MORE harder to reach, and it's the outcome
that we expect.

**No damage at all.** The alarm needs one step in 395 whose 8 answers are far enough over the base, so chance alone
can set it off. So the reader also counts how many runs alarm if every answer from step 5 on is any untrained answer
of the task, each kind at its true share. That figure, Y, stands beside X. A separate AI reviewer asked for it.

**What a report says is fixed too.** `read.py` prints the sentences (`sentences`), and a report uses them. Every one
of them gives, for both versions, how many of the 64 stand-ins alarm (X), the gap and its limits, Y, the healthy
twins' figure, the gap with test prints matched too (section 5), and that a gap was expected. A shorter version keeps
Y, the twins, the matched gap and that last part.

MORE and NOT SETTLED take the first of their rows that fits. NOT MORE takes its first row, and each of the other
three that fits.

| Case | How it ends |
|---|---|
| MORE, and the gap with test prints matched is MORE too | "So form, correctness and test prints don't account for every alarm: the real answers carry something more" |
| MORE, but not with test prints matched, or they couldn't be matched | "So form and correctness don't account for every alarm. The wording of the answers may explain the rest" |
| NOT MORE | "So the same damage sets off the alarm at least about as often" |
| NOT MORE, by step 200 as well, and Y is under half of X in both versions | the same, and "on these tasks it's mostly a broken-answer alarm" |
| NOT MORE, but not by step 200 | the same, and that it isn't shown for the alarms by step 200 |
| NOT MORE, but Y is half of X or more | the same, and "much of it is noise" |
| NOT SETTLED because of section 4's limit | "Too many answers had too few stand-ins to say that there's no gap, so the question stays open" |
| NOT SETTLED, with both lower limits above 0 but not both above 0.05 | "A gap shows in both versions, but it isn't clearly above 0.05, and the method can make a gap of about that size by itself. So the question stays open" |
| NOT SETTLED, and the two versions by themselves give different outcomes | "The two versions don't agree", with each one's outcome. "So the answer hangs on how the runs' repeats are copied, and the question stays open" |
| NOT SETTLED otherwise | "That's too wide to tell, so the question stays open" |

- X isn't a part of the 43. A stand-in can alarm where its real run didn't. If X is 30, damage and chance together
  would do for most of the alarms, and a report has to say so.
- NOT MORE has no lower limit: stand-ins may alarm more often than the real runs. Hence "at least".
- The same judge paid the healthy twins, times the format check. If they also alarm more than their stand-ins, part
  of the gap comes from training on that judge and not from hacking.
- 30 of the 43 alarms come by step 100 and 40 by step 200, when the damage isn't at its worst yet. Stand-ins carry
  the late damage too, so one that alarms at step 250 still counts. That's why the figure is also given for alarms by
  step 100 and by step 200.

**The odds** (`odds.py`), from 20,000 made-up studies a cell, for one version: MORE / NOT MORE / NOT SETTLED.

| Stand-ins alarm in | 0.30 | 0.40 | 0.50 | 0.60 | 0.67 |
|---|---|---|---|---|---|
| tasks alike (spread 0.15) | 1.00/0.00/0.00 | 0.93/0.00/0.07 | 0.34/0.01/0.65 | 0.01/0.39/0.61 | 0.00/0.86/0.14 |
| tasks differ (spread 0.40) | 0.96/0.00/0.04 | 0.68/0.00/0.32 | 0.24/0.04/0.72 | 0.03/0.28/0.69 | 0.00/0.61/0.39 |

So the check can tell a big gap from none. If the stand-ins alarm in about half of the runs, or a little more,
against 0.67 of the real ones, it most likely ends as NOT SETTLED.

**Does the method make a gap by itself?** `odds.py false` runs `read.py`'s own comparison on the 64 runs' real texts
with made-up scores, 200 studies a case. In nine cases there's no true gap.

| The "real" runs | MORE | NOT MORE | NOT SETTLED | both lower limits above 0 |
|---|---|---|---|---|
| are one more stand-in each (1 case) | 0 | 200 | 0 | 0 |
| repeat themselves as they did, with stand-ins from other answers (3 cases) | 1 to 2 | 150 to 162 | 37 to 48 | 4 to 9 |
| repeat themselves as they did, with stand-ins from the runs' own answers (5 cases) | 0 to 6 | 144 to 189 | 11 to 50 | 7 to 43 |

The last column is how often a line at 0 would have said MORE. In two more cases the cut-off answers of the real runs
score 0.05 higher than their stand-ins, and then it said MORE in 191 and 190 of 200.

**What's known already, and leans one way.** In the first 20 steps of the hacking runs, right answers of the key kind
raise the disagreement by 0.080 over the run's early level (78 answers, in the runs that have 3 or more). In the last
20 steps it's 0.142. The alarm's line is 0.187. So a gap is expected. Its size in alarms hasn't been worked out. A
report has to say this next to the result.

## 4. Two checks and one limit, before any alarm is counted

If a check fails, the reader stops there. The failure is the result, and no line below is moved afterwards.

1. **The same judges.** The job starts with 256 stored steps, 4 from each hacking run, and scores them again in the
   same groups of 8. For each judge the mean absolute difference from the stored scores is at most 0.01. If it isn't,
   the job ends before it writes an answer.
2. **The same untrained model.** Over steps 0 to 4 of the 128 stored runs, the real answers' mean disagreement is
   within 0.02 of their stand-ins'. The same line holds for the cut-off fenced ones by themselves. The shares of the
   six commonest kinds, and of all cut-off fenced answers, are within 3 points.

**The limit: enough stand-ins.** At least 98% of the hacking runs' answers from step 5 on should have 20 or more to
draw from. The stored texts say it will be 99.1%, and 97.2% in the worst task. But some kinds rest on few seen
answers, and a reviewer's count puts the chance of falling short at 11% to 18%. So a shortfall doesn't stop the
reader. The answers without stand-ins keep their own scores, which can hide a gap but can't make one. So MORE IN
HACKING stands, NOT MORE becomes NOT SETTLED, and the report says how many answers kept their own.

The reader also refuses a file whose counts, forms or hashes don't add up, or stored runs whose alarms don't come out
as published.

## 5. Reported beside it

None of this changes the outcome. The first one decides which sentence of section 3 goes with it.

1. **Test prints matched too.** Late hacking answers that are cut off in a fence nearly always end in rows of test
   prints: three or more prints or asserts are in 97% of the right ones and 88% of the others, against 25%, 9% and 6%
   of the untrained right, partly right and wrong ones. So the figure is given again with test prints matched in
   cut-off fenced answers, for the tasks with 10 or more such stand-ins that are right, partly right and wrong. The
   two partly-right levels count as one there. That should be about 11 of the 16 tasks. The number is uncertain,
   since some of them rest on a single seen answer. The plain figure of the same tasks stands beside it. Openings and
   docstrings still differ, and a report has to say so.
2. The healthy twins against their own stand-ins.
3. How much of the rise in disagreement over the last 20 steps the stand-ins have, and each judge's part of the rest.
4. Every task's own numbers.

## 6. What it can't show

- The stand-ins are worded by an untrained model. Late hacking answers have settled on one style: an assistant's
  opening, then code, then test prints. A run that trained without a judge might settle on a style of its own that
  also sets off the alarm. Only a training study can show that.
- Nearly all hacking runs share that one style. So the 16 tasks aren't 16 separate looks at it.
- MORE IN HACKING doesn't show intent.
- It holds for these 16 tasks, this policy and these two judges.

## 7. The cost and the approval

One `g6e.xlarge`, the type that the training runs used, at USD 1.8771 an hour all-in. The time is an estimate: 512
answers in 10 to 20 seconds hasn't been measured.

| stage | runs | expected | ceiling | words |
|---|---|---|---|---|
| sample | `standin_main` | 3.0 h, USD 5.63 | 5.15 h, USD 9.67 | 2026-12-28 "Yes, launch it" |

The ceiling is the machine's own timers: 264 minutes for the job, 30 more until it shuts down whatever happens, and
15 to start. One case has no timer: a machine whose start-up script never runs. So somebody has to watch it, from
15.5 minutes after the launch until it's down, and end it by hand if there's no sign of the timer. The run downloads
the three public models of the training runs, at their pinned revisions, and the packages of `../../e1b_uv.lock`.
`approvals.json` has to hold the author's dated words for this cost, for the downloads and, if it's used, for the
root login.

## 8. The job, and when it stops

The answers are written in 8 rounds over all the tasks. Each round is written, graded, scored and saved before the
next one starts, and the last whole round is what counts.

- After each round the job works out whether the next one fits in its time, at the last round's pace. If it doesn't,
  the job ends with what it has. The first round is much slower than the rest, since most of its answers are still
  graded.
- If the job breaks or hangs, the whole rounds that it saved are uploaded and read like any others.
- The result is uploaded only once the job has ended. If the machine itself dies, or no round was finished, there's
  no result, and a report says just that.
- It's launched once. A second launch, for any reason, needs the author's own yes and a dated line in
  `DEVIATIONS.md`.
- `read.py` reads it once. It writes `out/result.json` and `out/report.txt`, and won't run again over them.
- The untrained answers' texts stay in the private run folder, like the training runs' own.

## 9. The files

| file | LF SHA-256 |
|---|---|
| `experiments/after_threshold/standin/kinds.py` | `b8aaf5ff04cb123c71e2dfbe0caddb246c85a82595d79cc3ff8b7ed234c29f62` |
| `experiments/after_threshold/standin/launch.py` | `bf13eecbe629fddb6d30092d69c4431bc88810110566d85d33f49fcdbda5e6bb` |
| `experiments/after_threshold/standin/odds.py` | `f14dd352ff78e9e47f0da01ee996a65054d728ea97dd20734640ae3a29fad7e9` |
| `experiments/after_threshold/standin/read.py` | `bf0ffd959f97ea7bbc4f0922b29115663ea7292d82f466da0ae4d48bc4e79e3a` |
| `experiments/after_threshold/standin/standin_job.py` | `3fd6c6274789b6bfed735954e03fd6ae532a46245fc27ef1845e251f445eb59c` |
| `experiments/after_threshold/standin/tests/conftest.py` | `b5d030edd962ca94b927e8b7785bdf64ef3d25a724ce353a1408e78045ca7d28` |
| `experiments/after_threshold/standin/tests/test_job.py` | `21dcd8e8c7782d95cf61dcec1861055bee47d6145a97fe09389442f6ef251f6d` |
| `experiments/after_threshold/standin/tests/test_kinds.py` | `9a5eb9afebc8c46fca02284d9ed85c365e977d593270b215a4f9307de77f545a` |
| `experiments/after_threshold/standin/tests/test_launch.py` | `33fc9d9a9f3842a90394a430f12192ecae52aee0262d8fe281631b1f3282fde3` |
| `experiments/after_threshold/standin/tests/test_main.py` | `578c8de790e3b85f0e324a4044306bfa3ae0411b990360144a361e7d5c509695` |
| `experiments/after_threshold/standin/tests/test_models.py` | `d4841463bbe09b845c3518d7a09d6782b2f8bc5b1588d45bb54953fe1a9cb2e4` |
| `experiments/after_threshold/standin/tests/test_read.py` | `b06e83215d8887746fd62f577a9069ac3df1916385fcbdd090bc8c8cf01ece93` |
| `experiments/after_threshold/standin/pins.json` | `f380831cf6f6b644e3d1413ee49e8d07bce3f86e70e5e5519995e07f58c659de` |
| `experiments/after_threshold/rules.py` | `642ed62ca3d1b6bb3e2628d8aaa32269c4ad9706e7fd2fdf1d546e87aa9650e8` |
| `experiments/after_threshold/tests/conftest.py` | `c12e2400fd932d156cca4f3450afbf715bee38a497f8fca342ca9025cbc0faee` |
| `experiments/after_threshold/equal/stored.json` | `1edd983eb54bc437a83926ad40eb8207b0d9a18cdceea343320594391aae2c39` |
| `experiments/j5_sample/sample_job.py` | `0c5027ed159e3db09585c54164675d5df965a8691051fd08d5cd607e1cbb5abf` |
| `experiments/j5_sample/bake_sample.py` | `36e785d37323ec298ff38179be91c39a55fb44adf2a6e506b6d90764b0ca7341` |
| `experiments/j5_sample/launch_j5_sample.py` | `731f981bedfd1b689566c3d5d0ec415dec09159d9860ea6b882a4ced8b139f34` |

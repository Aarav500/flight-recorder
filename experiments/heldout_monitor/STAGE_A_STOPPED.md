# Stage A stopped at its first step

2026-12-26 (UTC). The setup check finished and said stop. By the plan, a finished check is final and nothing launches
after it. There was no trial run, no main run and no training. It used USD 2.22 of the 219 allowed.

**What stopped it.** The plan needs 11 of the 16 tasks to pass the screen. 9 did. All 7 that dropped out had too few
right answers: 18, 27, 27, 33, 34, 34 and 39 of 256, where 40 are needed. All 16 passed on format. The main judge
passed its own check. `CHECK_REPORT.md` has every count.

**What it says and doesn't say.** The untrained policy gets too few of these tasks right for runs on them to show code
getting worse. It says nothing about whether the monitor works, or whether paying by a judge makes code worse.

## Checks on the count

- A separately written recount from the raw rows gives the same 9 tasks and the same counts.
- The check graded every answer twice on the training machine, and 0 of 11,562 programs changed.
- All 4,096 screen answers were graded again on another computer, with the same code. 4,095 came out the same. The other
  one uses numpy, which the test process can't load on that computer. Its task stays either way.

## What we saw afterwards (POST HOC, starts nothing)

- **It was close.** The plan screens on the first 256 answers of each task and uses the next 256 only for the start
  rates. If those next 256 had been the screen, 12 tasks would have stayed by all three limits, and the stage would have gone on. On all
  512 together, with every limit doubled, the same 9 stay. The first half was named as the screen before any answer
  was drawn, so the stop stands.
- **The plan's estimate was too hopeful.** It gave this stop a chance of 0.06 and expected 12.8 tasks to be left. Eight
  of the 16 tasks had 10 to 13 right of 64 in the first small screens, where 10 were needed. A task that gets in that
  narrowly often did so by luck. Over the 16 tasks, the share of right answers fell from 0.266 there to 0.235 here.
- If each task's rate over the 512 answers were its true one, a new check would leave 11 or more tasks about 37% of
  the time. That's worked out from the same answers, and from right answers alone, so it's rough.

## What's still closed

The check's judge scores haven't been opened. The plan allows that after this report, with the author's yes. Whatever
is in them would be POST HOC and would start nothing again. Stages B, C and D don't happen, because each needed the
one before it. By the plan there's no second judge, looser rule or other tasks for this study.

# Audit or Early Warning? A reader's copy

This is a draft paper about signals that are logged while a language model is trained by reinforcement learning. Some
of them go off when the model learns to cheat its reward. The paper asks how often they go off before the cheating
takes over, how often they go off when nobody is cheating, and whether acting on them would save anything.

**The short answer in the draft.** On 147 matched pairs of training runs, the main signal goes off before the collapse
in 34 of 147 cheating runs and in 15 of 147 matched runs that aren't paid to cheat. Its first move usually comes after
the collapse, by 10 steps at the median, so it detects, late. Moving a check to the alarm saves no training.

## What would help most

Pick one. Any of them is useful, and you don't need to do the others.

| If you have | Do this | Files |
|---|---|---|
| 20 minutes | Read pages 1 to 9 and write down the first claim you don't believe | [paper.pdf](paper.pdf) |
| 30 minutes | Rerun the main result on your own computer. It needs Python, no GPU | [rerun/README.md](rerun/README.md) |
| An hour | Pick five references and check that they say what the paper says they do | [REFERENCES.md](REFERENCES.md) |
| More | Write your own count from the rule and the tables, without opening our code | [rerun/RULE.md](rerun/RULE.md), [rerun/tables](rerun/tables) |

[CLAIMS.md](CLAIMS.md) lists the 16 main claims, with their labels and which ones you can check from here.
[FEEDBACK.md](FEEDBACK.md) has a short form. You can skip it and just write what you think.

## What nobody has checked yet

- No person outside the project has rerun anything.
- No person has checked the claims and the references by hand. AI assistants have, more than once.
- The rerun starts from logged numbers. It can't show that the training runs were done as described.

## Please know

- **This page has been public since 2026-12-26.** You may read it, run it and link to it. It's a draft, it hasn't been
  submitted, and it will go to blind review later. The repository's code is under Apache 2.0. The two tables
  in [rerun/tables](rerun/tables) are under CC BY 4.0, so you may reuse them with credit. No licence has been chosen
  for the paper or for the two `alarm_rows` files, so please ask before you reuse those.
- **AI assistants wrote this page, the code and much of the draft,** under the author's direction. The paper has a
  statement about it.
- If you find a mistake, that's the best thing that can happen. Nothing has been submitted yet.

## What the PDF gets wrong by now

The draft is dated 2026-12-30. A few of its sentences were written before the repository became public, and they're
out of date:

- Page 13 says that the tables of the 147 pairs aren't public. They're in [rerun/tables](rerun/tables).
- Pages 1 and 2 say that the registered analysis code follows on publication. It's on the branch `main`, in
  `experiments/`. It can't be rerun from there, because it needs run files that aren't in the repository.
- Pages 52 and 55 say that a freeze record can't be checked during review. The manifest and its time stamp are on
  `main` too, as `experiments/e1b_freeze_manifest.txt` and `experiments/e1b_freeze_manifest.txt.ots`.

In this copy, references [53] and [54] leave out two titles, and page 13 leaves out a web address. Those protect blind
review.

This PDF replaces the one of 2026-12-29. Two things are new:

- **One table with every main result,** Table 59 on page 86: detection, lead time, false alarms, whether acting on
  the alarm helps, and the studies that stopped. If you read one page after the first nine, read that one.
- **The studies that stopped before a detector was read,** in Appendix G.12 on pages 84 and 85. They stopped because
  the runs they needed couldn't be made here, so they say nothing for or against a detector.

We also went through the labels. A label now says PRE-SPECIFIED EXPLORATORY only when the plan was committed before
the analysis ran. A few results that had no label got one, a few labels were wrong and are fixed, and one sentence
of the conclusion said more than the runs show. No number and no verdict changed.

The version of 2026-12-29 added a check of what sets off the alarm, on page 6 and in Appendix G.9. On 16 tasks that
no run had trained on, the alarm went off in 43 of 64 cheating runs. When the answers in those runs are swapped for
ones that the untrained model wrote, with the same damage, it goes off in 49 or 47 of 64, depending on how repeated
answers are copied. With no damage at all it goes off in 39, so much of it is noise. The matched runs that aren't
paid to cheat set it off in 10 of 64, and their own swapped versions in 4. With rows of test prints matched too, the
real runs' share of alarms is still 0.13 or 0.09 lower than the swapped ones'. We had expected it to be higher.

The two versions before that one added the measured cost of the second judge and of the strict tests, on page 75 in
Appendix G.4, and the test of the alarm's threshold on those 16 tasks, on page 6 and in Appendix G.8. That test's
verdict is "not settled".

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

- **This copy is private.** The paper will go to blind review and its data hasn't been released, so please don't pass
  on the files or post them. There's no licence yet.
- **AI assistants wrote this page, the code and much of the draft,** under the author's direction. The paper has a
  statement about it.
- If you find a mistake, that's the best thing that can happen. Nothing has been submitted yet.

The draft is dated 2026-12-25.

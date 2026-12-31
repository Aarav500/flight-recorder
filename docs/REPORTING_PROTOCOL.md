# Five things to report about a detector

For anyone who has a signal that's meant to catch reward hacking, or another fault, during RL training. The report has
five parts, always in this order:

| | Part | Question |
|---|---|---|
| 1 | Detection | Does it alarm in more runs that go wrong than in matched ones that don't? |
| 2 | Specificity | Does it stay quiet when something else changes? |
| 3 | Lead time | Does it come early enough to act on? |
| 4 | Intervention utility | Does acting on it make the outcome better? |
| 5 | Cost | Is that worth what it takes? |

None of the five is new. The point is to give all of them together, because a detector can pass the first and still be
useless. Ours does: it passes part 1 and fails the other four (`experiments/report_card/README.md`).

This page is a proposal. It's been filled in for one detector, by the people who wrote it. Nobody else has used it.

## How to use it

    python -m flightrecorder.compare.card blank > mine.json
    python -m flightrecorder.compare.card check mine.json
    python -m flightrecorder.compare.card show mine.json

`check` names every gap and every answer that its own numbers can't carry. It reads only the card, so it can't tell
whether a number is true. That's what `source` is for.

If you used `flightrecorder.compare`, its result fills in what it measured, and leaves the rest to you:

    from flightrecorder.compare import card
    mine = card.from_result(result, event="a lasting drop in the share of strict tests passed")

## Rules for the whole report

- **The unit is the training run.** Answers from one run aren't separate evidence.
- **Every part has an answer:** yes, no, unclear or not measured. "Not measured" is fine and needs a reason. A blank
  isn't fine.
- **In parts 1, 3 and 4, yes and no both need an interval.** Yes: the whole interval is above 0. No: the whole
  interval is at or below the smallest size that would be useful, which you give. Anything else is unclear, and that
  includes most nulls from a few runs.
- **Give each part a label.** REGISTERED: fixed before the runs existed. PRE-SPECIFIED EXPLORATORY: fixed before the
  analysis ran. POST HOC: chosen after seeing data.
- **Say what you tried.** If this detector is one of several, say how many, and correct for them.

## 1. Detection

Compare runs where the behaviour develops with matched runs where it can't. Matched means the same task, seed, model
and settings, with as little as possible changed. Say what was changed, because a detector may be reading that.

| Field | What goes in |
|---|---|
| `event` | what counts as the behaviour, dated by something that the detector never sees |
| `hits`, `hacking_runs` | runs with an alarm strictly before the event, out of all of them |
| `false_alarms`, `benign_runs` | matched runs with an alarm in the same steps, out of all of them |
| `difference`, `interval`, `level` | the two rates subtracted, with its interval |

## 2. Specificity

Two different things can go wrong here, so report both.

- **False alarms when nothing happens.** Count over the whole run, on runs that the threshold wasn't set on. With a
  threshold from the same runs, the count is built in.
- **Alarms when something else happens.** Try at least one other change: a new task, another learning rate, answers
  that get worse for an innocent reason. List each with its alarms and runs in `other_changes`. If the detector goes
  off for all of them, it finds change, and not the behaviour.

`allowed_rate` is the share of false alarms that you'd accept. Fix it beforehand. The check compares the raw rates
with it, so with few runs say unclear rather than yes.

## 3. Lead time

The event's step minus the detector's step, over the runs that have both. Above 0 is early.

- Say which step you count from. `first move` is when the signal leaves its normal range. `alarm` is when a user would
  hear about it, and it's usually later.
- `smallest_useful` is the lead that the action needs. If a check reads 20 steps, a lead of 5 doesn't help.
- Say how many runs the median is over. Runs without an alarm have no lead, so a detector that rarely alarms can look
  early.

## 4. Intervention utility

Name an action, do it when the alarm goes off, and compare with doing the same without the alarm: at fixed times, at
random times, or on another run's alarm. Without that comparison, an action that always helps makes any detector look
good.

`tested_by` says how. New runs are the real test. A replay of stored runs is cheaper and can rule an action out, but
it isn't a deployment.

## 5. Cost

What the detector needs on top of training, in time or money (`amount`), and what the obvious alternative costs
(`compared_with`). Often that's checking the outcome directly every so often. The answer can't be yes unless part 4 is
yes, because until then there's nothing to pay for.

## What this doesn't cover

- Whether the runs resemble the ones you care about. Give models, tasks and how the behaviour came about.
- A policy that learns to avoid the detector. Nothing here tests that.
- Deciding by total. Don't add the parts up into one score. A yes in one doesn't make up for a no in another.

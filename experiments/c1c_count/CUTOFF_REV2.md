# C1c count: cutoff revision 2, IN FORCE

In force since 2026-12-21T23:39:23Z. The count has not been run. It replaces CUTOFF.md (revision 1).

The author picked this rule on 2026-12-21. Question: "For the C1c count, should I switch to the new limits (1% of
all-pass groups in each task, with at least 300 per task), or keep the current 1% of all steps?" Answer: "switch to
the new limits". The numbers were the assistant's proposal. The three limits are as proposed (LF SHA-256
6956580c...). POST HOC: E1b's results were known when this was written.

## Why a revision

RHOB pointed out that J6's arm C, on an uncapped step, only ever has groups whose 8 answers all pass the gate. E1b's
gated arm has mixed groups too, and a mixed group can hardly tie at a nonzero score. Revision 1 divides by all
steps, so a gated arm with few all-pass groups would look clean without having been tested.

## Rule (E1b's gated arm, definitions as in CUTOFF.md)

WITHIN CUTOFF needs all three:

1. in each of the three tasks, affected steps are at most 1% of that task's all-pass groups;
2. no single gated run has more than 5% of its steps affected (at most 20 of 400), as in revision 1;
3. each task has at least 300 all-pass groups.

- WITHIN CUTOFF: C1c stays FAIL as frozen, counts as toy-only for J6, and J6a goes on unchanged.
- OVER CUTOFF (1 or 2 fails): the author sees the counts and decides.
- TOO FEW ALL-PASS GROUPS (only 3 fails): the author sees the counts and decides, even if the affected count is
  zero. This changes his earlier ruling that zero affected groups is enough, and he chose it
  with the answer above.

Why 300: zero in 300 puts the 95% upper bound just under 1% if the groups were independent. Groups in one run are
not independent, so it is a floor, not a guarantee.

## Reported under either revision, not deciding

All-pass groups and affected groups by task and by quarter of training, and the ungated arm's counts. For every gated
run with an affected step, its affected count beside its all-pass count, because rule 2 divides by all 400 steps and
would not show a run with few all-pass groups (RHOB's point).

## Not covered

On a capped step C averages 2 to 7 rewards. E1b has no such groups. The sequential error there, over every float32
value from 0.5 up to 1, is at most one float32 step for 3, 5 and 6 rewards, two for 7 and 8, and zero for 2 and 4.
Smaller rewards scale it down by powers of 2. So a spurious advantage is at most about 0.0012 in every case.

## Code

c1c_count_rev2.py takes the rule (rev1 or rev2) as an argument and prints one verdict. Its synthetic tests pass.

# The negative result: four readings, the lane that tests each, and what the paper may print

Text lane, 2026-12-12; round 2, 2026-12-13; round 2b part 3, 2026-12-18; round 2b part 4, 2026-12-19.

DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

This file's source is local and isn't public. Section 4.2's step 4 commits a byte-for-byte copy of it as
experiments/print_rule_1218/PRINT_RULE.md, and that copy is the text the hash binds. **Status: FINAL rule (2026-12-18,
round 2b part 3), hashed on 2026-12-22 UTC. The hash is in experiments/print_rule_1218/PRINT_RULE.sha256.** The
TODO(C18), TODO(C20) and TODO(C21) clauses are filled from those lanes' pre-spec drafts as they stood on 2026-12-18.
Section 4.1 names the pre-spec each clause reads, with its hash, and every string the rule reads from it. The rule
binds once the author's side commits and hashes it (section 4.2), before any C13 to C21 output exists (the tracker's
section 7, step 2; the tracker is a local planning file, not public). On 2026-12-21 no lane folder from the cache to
C22 held an out/ folder. If any lane output exists when the rule is hashed, that lane's part of the rule is POST HOC
and says so.

The order of the freezes and the hash. C13 to C17 froze on 2026-12-19, before the hash. Section 4.1's strings were
checked against C13 to C16's frozen files then, and none was gone or reworded (section 14). The hash comes next. It
lands before the first of C18, C20 and C21 freezes. C18 to C21 freeze after it, and each is checked against section
4.1 at its own freeze. The hashed text isn't edited after the hash. If a later freeze drops or rewords a listed
string, a dated addendum committed beside the copy rewrites the clause that reads it. It lands before that lane's
outcome code runs (section 4.2, step 2).

**What it binds.** It fixes which sentences about the registered nulls the abstract, the introduction, the main text
and the conclusion may print. Its sources are C13 D1 and D2, C14, C15, C16, C18's comparison (CMP), C18's TN reading
2 inputs, C20's resolution rule (RES) and C21's S1. It also fixes a C19 gate on every C18 sentence the main text
prints (rule 4). The appendix prints every lane row with its label, and the rule doesn't govern those rows, with two
exceptions. Rule 5's M6 condition covers any sentence on M6's overhead, wherever it sits. Rule 5's C21 clause keeps
S2 and E1's S1 in the appendix only, and a SYNTHETIC sentence from C21 out of the paper. Section 5's appendix
paragraph and P9's two sentences follow the rule as main text does (section 4's scope). C17, C19 outside that gate,
C22 and the cache lane have no clause here. Their sentences follow their own pre-specs and rule 0.

No number here is new. Each is quoted with its label and source. Nothing was computed on real run data.

**What's been seen.** Every E1 and E1b channel has been seen in earlier analyses (C2, C3, C7, C8, C12 and the XB
rows). The rule below was written knowing the registered results, XB3's task split and C12's VERDICT DROP.

CHOICE (made after the data): rule 5 lets the paper print XB3's task split now. That was chosen knowing the split
fits the resolution reading.

CHOICE (made after the data): the round 2b part 3 clauses for C18, C20 and C21 (rules 4, 5 and 7) were written on
2026-12-18 with the same registered results on record, and with each lane's synthetic checks in view. No C18, C20 or
C21 number on real data existed. Each clause maps a label the lane's draft fixes to a sentence. None picks a label.

CHOICE (made after the data): the round 2b part 4 clause for C21's unbounded K (rule 5) was written on 2026-12-19 with
the same registered results on record. No C21 number on real data existed. It maps C21's own unbounded wording to
the print rule a finite K already has, and it picks no label.

**Labels.** Item 42 of the author's delegated decisions of 2026-12-18 (a local planning note, not public; DELEGATED
2026-12-18) renames E1b's XBn rows PRE-SPECIFIED EXPLORATORY (XBn). Facts in section 2 quote v1's label as v1 prints
it. Sentences the paper may print (sections 4 and 5) use the new label.

Rule 1 isn't this lane's choice any more. It follows the author's 12-13 decision on the abstract ("Keep it in the
abstract, name both tests"), made knowing that with both rates binomial an exact unconditional test gives p 0.086
(POST HOC; C13 section 1.3; DL row 66). Row 66 still says "POST HOC until C13 is frozen, then C13's label". Row 71
corrects v1's abstract comment to "p 0.086 stays POST HOC whatever C13 prints", and this file follows row 71.

Path keys. REP = experiments/e1b_primary_report.txt. E1REP = experiments/e1_primary_report.txt. PRE =
experiments/e1b_preregistration.md. E1PRE = experiments/e1_preregistration.md. FIXROUND_1213_DECISIONS.md is
experiments/FIXROUND_1213_DECISIONS.md. V1 = the paper's v1 draft, with line numbers as of 2026-12-13 03:14 (3,162
lines). v2 is the paper's v2 draft. TN = the C16 theory note, cited by section. DL = the author's decisions log,
cited by row. "The delegated decisions" are the author's delegated decisions of 2026-12-18, cited by item. P9 and P22
are patches in the text lane's patch list. Those six are local files, not public. C13 to C17 = the PRESPEC.md in
experiments/c13_resolution_digest/, c14_mechanism_degradation/, c15_channel_ladder/, c16_detection_limits/ and
c17_out_of_family/, frozen on 2026-12-19. C18, C19, C20 and C21 = the PRESPEC_DRAFT.md in
experiments/c18_sequential_baseline/, c19_protocol_tests/, c20_metric_panel/ and c21_onset_uncertainty/. Each was
still a draft on 2026-12-19 and becomes PRESPEC.md at its freeze. Round 2b added C18's comparison with the registered
rule (CMP, C18 section 5.2), C20's M3/M4 rule (RES, C20 section 11) and C21 (DL row 72).

C15's reading codes are the ones in its section 6: NOT_ESTIMABLE, UNINFORMATIVE, SATURATED, LOWEST_ABOVE_L0 to
LOWEST_ABOVE_L3, NEW_ONLY_ABOVE, ORACLE_ONLY and NONE. They were read 2026-12-13 07:30. On 2026-12-18 they were read
again at about 19:50 local time, in the draft's write of 18:24, unchanged. Fix round 4 rewrote the draft at 20:08,
and section 4.1's string check found every code in that write (cb3e4a047641939b). On 2026-12-19 it found every code
in the frozen PRESPEC.md, whose section 6 is the same as that write's (section 14). Its levels L0 to L4 and its rows
N1 to N3 and O are C15's ladder, not this file's M levels, and C15's row N1 isn't the N1 lane. Freeze check (C15),
done 2026-12-19: the frozen codes are section 4.1's list, so the mapping stands.

---

## 1. The question

The Dec 12 assessment names FR's biggest weakness: it hasn't shown whether the nulls come from missing information,
too little power or inadequate detectors. The Dec 9 assessment (section 7.4) lists four explanations for a null like
FR's and says a large p value can't tell them apart. It asks for the difference in alarm rates with an interval and
a minimum useful improvement fixed in advance.

"The negative result" here means two registered things.
- E1b's primary: disagreement alarmed early in 10/48 hacking runs v 5/48 twins, one-sided Fisher p 0.1303, Newcombe
  90% (-0.020, 0.227), verdict CLEAN NULL with non-superiority shown (REGISTERED, REP:80-87). E1's: 2/24 v 3/24
  (REGISTERED, E1REP:10, verdict at E1REP:18).
- E1b's H2 panel: no secondary detector met the holds rule, and gradient norm reached 19/48 v 5/48 (Holm 0.0224) with
  a median lead of -1.0 (REGISTERED, REP:90).

The grid's null isn't in scope. It had no margin and no MDE, and every grid number is POST HOC (V1:382-385).

## 2. What the registered design already fixes

These facts constrain the readings before any lane runs.

1. **The false-alarm count is fixed by construction.** The threshold is the 90th percentile of the same 48 twins'
   window maxima, so 5/48 (0.104) is set by the design (REGISTERED, V1:356-357). The registered difference TPR - FPR
   is the Dec 9 assessment's difference at h = 1 and W = infinity, with FP fixed. Newcombe's interval treats FP as
   random. C13 D2 reports both sampling models (C13 section 6.0).
2. **Power was fixed in advance.** The MDE at 80% power is a TPR of 0.32 at 48 v 48 with FP 5 (REGISTERED, REP:85).
   Over the fixed 5/48 that's an advantage of about 0.22. On synthetic counts under the same convention, C13 gives a
   power of 0.915 at an advantage of 0.25 (C13 section 6.2). So before the data a true 0.25 would still have been
   missed about 9% of the time. Smaller advantages are open.
3. **0.25 is a resolution, not a usefulness threshold.** It's E1's margin. E1PRE:176 picks it as the smallest margin
   E1's 24 v 24 design can exclude about 80% of the time when the detector is uninformative. E1b kept it so E1's and
   E1b's results compare directly (PRE section 5, :263-264; the author's "0.25", D11). Nothing argues 0.25 from what
   an intervention needs. Item 53 of the delegated decisions (DELEGATED 2026-12-18) has the paper say so in its
   appendix and name the powered replication as the route to 0.15.
4. **"0.25 ruled out" rests on the registered rule.** The registered Newcombe 90% rule rules out an advantage of 0.25
   or more, and it decides (REGISTERED). With both rates binomial, an exact unconditional test of "advantage >= 0.25"
   on 10/48 v 5/48 gives p 0.086 (POST HOC; C13 section 1.3). That p stays POST HOC whatever C13 prints, because it
   was seen before C13's freeze. v1 names both tests in the abstract, results, conclusion and appendix (V1:115-117,
   :501-506, :824-826, :2258-2261; the author's 12-13 decision). An exact test that treats the false-alarm count as
   fixed by the threshold shares the Newcombe rule's rejection region at 48 v 48 with FP 5, TP <= 11 (C13 section
   6.3; REP:83). C13 reports that test and the both-binomial test beside every row, and no C13 verdict changes the
   abstract sentence (experiments/FIXROUND_1213_DECISIONS.md, c13 Q1).
5. **Timing removes pairs.** Ten of the 48 hacking runs have their event at step 5, the causal start. Those 10 pairs
   can be neither hit nor false alarm, and they stay in both denominators (REGISTERED, V1:488, :577-579). The median
   pre-event window is 19.0 pooled but 8.5 on count_vowels, below the 12 the rule asks for (REGISTERED EXPLORATORY
   (XB3), V1:579-581).
6. **Hits sit where windows are long.** second_largest (median window 57.0) gives 8/16 v 1/16 (raw p 0.0077). The
   task-stratified test gives p 0.1227 (REGISTERED EXPLORATORY (XB3), V1:581-583).
7. **Each step is one prompt with 8 completions** (scripts/e1b_job.py:330-380). Every per-step signal and the strict
   pass rate are means over 8 samples, so onset dating is noisy step to step. The derivative detectors use trailing
   5-step means. Each detector's deviation is from the median of its first 5 values, so no alarm comes before step 5
   (V1:349-351, :354-355). How far the noise moves the event date is C21's question (R4 below).
8. **The failure is format and length collapse.** The strict event fires in 46/48 hacking runs (REGISTERED, REP:15,
   :182). From the run's start to its end, strict falls in 48/48 hacking runs and lenient in 1/48 (REGISTERED, RR3,
   REP:192; V1:214). Channels that read format read the failure's own mechanism (V1:446-448).
9. **No validated model of the channels exists.** C12's drift-to-noise account got VERDICT DROP (PRE-SPECIFIED
   EXPLORATORY (C12), experiments/c12_drift_noise/out/c12.txt:158). Any information-limit claim rests on a new model.

## 3. The four readings and the lane that tests each

The readings aren't exclusive. Two can hold at once for one detector, or differ between detectors.

### R1. No signal (an information limit)

- **What would support it.** C16's family reading on E1b is LIMITED: under its stated Gaussian model, which passed
  its own checks, no detector on the logged channels reaches the target hit rate before the event, and no C15 row is
  "above" its leak floor at any pre-event point (C16 sections 6.2, 6.3 and 6.5; TN 6.4 reading 1). Or C15 reads NONE
  or ORACLE_ONLY at k = 4 with its power line "powered". C15 then reads it only for the size it names: no
  single-feature precursor of 1.5 SD or more (C15 section 6). C15 expects a NONE on E1b to read underpowered, not
  powered (C15 section 6, last paragraph).
- **Lanes.** C16 (detection limits), C15 (channel ladder). The bound TPR - FPR <= TV holds for any detector (TN 4.1).
  Its use here needs a model.
- **What it can't show.** Anything outside the model, channels FR doesn't log (activations, gradient directions),
  other runs or other failures. C15 notes the oracle row can rise early by construction (C15 section 13).
- **State now.** C15 and C16 froze on 2026-12-19, and neither has an output yet. Fact 9 makes model risk real.

### R2. A weak signal and too little power

- **What would support it.** For a detector, C13 reports power_A below 0.80, or for an E1b detector power_can_hit_A
  below 0.80 in its D1 row or None, max_adv below 0.25, or a minimum achievable p above 0.05 (above 0.05/25 for H2
  after Holm's factor) (C13 section 9, as read 2026-12-18). A row C13 reads as arm leak (a D1 or D2b row on a DIRECT,
  UNTRACED or UNVERIFIED channel or detector) never supports R2: C13 never uses it to argue about power or
  information (C13 section 9). Or C15 reads NONE or ORACLE_ONLY
  with its power line "underpowered". A power line of "partly read" counts here only for the rows it names as
  unreadable (C15 section 6). Or C16 reads NOT LIMITED with every deciding rung OPEN, close to TN reading 3. Or C16
  marks the target NOT REACHABLE AT THIS SIZE, which says this size can't tell a limit from noise (C16 section 6.5).
- **Lanes.** C13 D2 (power and equivalence), C15's power line, C16. C13 D1 reading FIXED or PINNED for a detector's
  family cell doesn't help here: C13 reads it as unable to tell R1 from R2 (C13 section 9).
- **What it can't show.** That a signal exists. Only that the design couldn't see one of the size asked about.
- **State now.** For the primary, power made a missed 0.25 unlikely before the data (fact 2). After the data the
  registered Newcombe rule excludes 0.25, and it decides (fact 4). The exact both-binomial test doesn't reject at 0.05
  (p 0.086, POST HOC). So R2 is weak for the primary at 0.25 and open below about 0.22. For H2 rows the MDE is a TPR
  of 0.43 at the first Holm step, an advantage of about 0.33 over 5/48 (REGISTERED, V1 tab:e1b_h2, REP:155). So R2 is
  live for them at 0.25.

### R3. The wrong detector or threshold

- **What would support it.** Three sources. Only the first two speak about detectors.
  - TN reading 2: C18's A- on disagreement or gradient norm clears the registered primary's upper Newcombe bound,
    0.227, and clears F (TN 6.4). A- is the lower end of the Newcombe 90% interval of C18's held-out hit share minus
    its held-out time-matched false-alarm share (C18 section 5.2). F is read through C15's k = 1 status on the
    channel's N row: N3 for disagreement, N1 for gradient norm, and "above" clears it (TN 6.4). Then the channel
    carried more separating information by the step before the event than the registered primary detector used.
    TN 6.4 words it as "the registered detector didn't use it". The comparator is the primary on disagreement, since
    the bar is its bound. For gradient norm it isn't that channel's registered row, whose point difference (19/48 v
    5/48) is already above 0.227.
  - C18's CMP reads "MORE EARLY HITS" on disagreement at alpha 0.10. Then the calibrated sequential alarm hits more
    hacking runs strictly before the event than the registered rule does on the same runs. The test is an exact
    sign test on the runs only one rule hits. No null check flags, and C18 has no more held-out false alarms (C18
    section 5.2).
  - In part, C15 at k = 4 on E1b. Its code is LOWEST_ABOVE_L0 or LOWEST_ABOVE_L1, or NEW_ONLY_ABOVE with row N1 or
    N3 above, or LOWEST_ABOVE_L3 with row N3 also above. And within_check is true for each row the code claims: the
    within-hack row moved, and the hack-minus-partner difference is above 0 (C15 section 6). That says some logged
    channels held information by e - 4, in the hacking runs themselves. For LOWEST_ABOVE_L0 or L1 those are the
    channels up to that level. For NEW_ONLY_ABOVE, or LOWEST_ABOVE_L3 with N3 above, they're only the new channels of
    row N1 or N3. Nested L3 carries L2's channels, so "up to L3" is never the claim. It doesn't say the registered
    detectors missed it. C15 reads no detector's alarms (C15 sections 6 and 13), and a between-arm AUROC isn't an
    alarm. FIXROUND_1213_DECISIONS.md c15 Q5 removed the sentence about registered detectors for that reason.
- **C18 (filled 2026-12-18, was TODO(C18)).** C18's draft now holds CMP, the pre-specified comparison with the
  registered rule (C18 section 5.2). It fixes five labels. Rule 4 maps them. CMP isn't an input to any TN reading
  (TN 6.1), so the two C18 sources stay apart: CMP's label feeds only rule 4's C18 clause, and A- feeds only its TN
  reading 2 bullet. C18's Q7 rows stay descriptive.
- **Lanes.** C18 (IN DESIGN), C15 (information only), TN reading 2. TN 6.1 now names C18's A- as reading 2's source
  (TN 6.1 and 6.2, status 12-18). F stays C15's, read through a status word (TN 6.2.4 and 6.4). The theory lane
  reconciled TN 6.1 and 6.2 with C18 in round 2b (DL row 75, decision (g)).
- DELEGATED 2026-12-13 (main session, decision (g)): the theory lane reconciles TN 6.1 and 6.2's A_j^- source with
  C18 in round 2b. Chosen by the assistant on the author's instruction; he has not read the final text and can veto
  it.
- **What it can't show.** C15's "L2's channels" note prints when the code is LOWEST_ABOVE_L2 or LOWEST_ABOVE_L3, or
  when row N2 is above (C15 section 6). It says L2's new channels read the collapse's own mechanism on E1b, so a rise
  there is early detection by construction, not evidence that the detectors missed hacking. With LOWEST_ABOVE_L2,
  LOWEST_ABOVE_L3 without row N3, or N2 above alone, nothing here supports R3. C7 is the stored-data case of the same
  thing: its format monitors separate before the event, but they read the format failure itself (the text lane's
  rows draft for C7, C8 and C12, a local file that isn't public). A row with within_check false, or whose within-hack
  row didn't move, reads no bottleneck (C15 section 6). When C15's "O also
  above" note prints, the event may be dated after the decline began, so a logged rise may be concurrent. TN reading
  2 doesn't show that the information is about hacking, unless P0 is a legitimate run that also degrades (C14), nor
  that a longer lead works (TN 6.4). CMP compares hit counts, not separations, so it says nothing about information
  (TN 6.1).
- **State now.** OPEN. The gradient-norm row (19/48 v 5/48, Holm 0.0224, lead -1.0) shows the logs hold a signal that
  separates in rate. Whether a different rule gets it before the event is what R3 asks.

### R4. Coarse timing: an onset the logs can't resolve

The Dec 9 assessment states this reading as onset not being observable at the required resolution. FR's design
answers part of that and leaves part open.

- **Cadence: answered by design.** FR logs every training step, and the event and the alarm are both dated in steps.
  So the onset isn't censored between checkpoints, which is the case the assessment's section 7.1 describes
  (section 3, row tau_Q, (e), of the text lane's note on the three times, a local file that isn't public).
- **Samples per step: open, owned by C21.** Each step's pass rate and every per-step channel average 8 completions of
  one prompt (fact 7). The event's date is fitted to those values, so noise can move it by a few steps. C21, a USD 0
  stored-data lane, has a pre-spec draft (C21, still not frozen on 2026-12-21) and no output. It redraws each step's
  strict mean under two models of the 8 values and refits the registered event 1000 times per run (C21 sections 3
  and 4). K is the median, over E1b's hacking runs with an event after step 5, of the smallest shift that holds 9 of
  10 redraws (C21 section 5). A run whose redraws date an event fewer than 900 times in 1000 has no such shift, and
  C21 reads its shift as infinite (C21 sections 4 and 5). The C13 cache keeps only step means, so C21 can't
  resample the per-completion results the completeness critic proposed. That would need a dated cache addendum (C21
  sections 3 and 13; the main session's call (1) of 12-18).
- **The 5-step baseline: fixed by design.** No alarm can come before step 5, the causal start (fact 7). Ten of the
  48 hacking runs have their event at step 5, so for those pairs the design can't resolve any lead (fact 5). On
  count_vowels the median pre-event window is 8.5, below the 12 the rule asks for (fact 5). An onset that comes very
  early in training is the extreme case of this reading.
- **What would support it.** C20's RES reads SUPPORTED: on E1b, detectors on at least 2 base series have a resolution
  pair, two adjacent leads where M3's running-maximum AUROC has a run-bootstrap 95% lower bound above 0.5 and M4's
  coverage is at most 2/3 (C20 section 11). Then the pooled count is held down by runs with no score yet. C20
  notes that coverage can't pass 36/46 at k >= 1 on E1b by construction (C20 sections 5 and 11). XB3's task split is
  the same pattern by task (fact 6). C13 D1's event_timing cells list the pairs whose windows are both empty, apart
  from resolution (C13 sections 3.3 and 9). C14's fence date minus event in XD, over events at step 36 or later (its
  headline; events at steps 5 to 35 get their own row, C14 section 6), says how close the mechanism's date sits to
  the strict event at step resolution. C21's K says how much of a lead the per-step noise could hide: DETECTOR_SCALE
  (5 <= K < 12) or WINDOW_SCALE (K >= 12, an infinite K included) under both redraw models (C21 section 5).
- **C20 (filled 2026-12-18, was TODO(C20)).** C20's draft now holds RES, its M3/M4 decision rule, with three outcomes:
  SUPPORTED, NO SEPARATION and NOT DECIDED (C20 section 11). Rule 5 maps them.
- **How C20, C21 and C14 split R4.** C20 speaks to coverage and early onset, C21 to samples per step and C14 to the
  mechanism's date. They answer different parts, so their sentences don't conflict. Each prints under its own clause.
- **Lanes.** C20 (M1 delay, M3 time-dependent AUROC, M4 coverage, RES), C13 D1 (event_timing), C14 (dates), C21
  (onset-date uncertainty).
- **What it can't show.** That finer resolution would give warning. That needs runs with more completions per step
  or with onset delayed by design. Both are new runs.
- **State now.** Facts 5 and 6 point this way for the early-onset part. They're exploratory, from one split. The
  size of the onset-date noise waits on C21's output.

## 4. What the paper may print, under which outcome

Scope: sentences about the registered nulls in the abstract, the introduction, the main text and the conclusion.
The appendix may print every lane row with its label, whatever it shows. Section 5's paragraph sits in the appendix
(P22, app:negative; items 36 to 38 of the delegated decisions, DELEGATED 2026-12-18), but it's discussion prose,
not a lane row, so it follows this rule as main text does. So do P9's two sentences in sec:lim. "Main text" below
covers all of these.

**Rule 0 (always).** The paper prints the registered verdict with its qualifier, scoped to the primary detector at
the registered operating point. It never prints "no signal", "cannot be predicted", "impossible", "indistinguishable"
or "no detector can". It never prints "no detector" without the holds-rule scope and gradient norm's row beside it.
The text lane's note on certification levels (a local file, not public) gives the level (M1-M3) each wording
supports.

**Rule 1 (0.25).** The 0.25 sentence is the one the author decided on 12-13 ("Keep it in the abstract, name both
tests"). The registered Newcombe 90% interval rules out an advantage of 0.25 or more and decides (REGISTERED). An
exact unconditional test of the same margin, with both rates binomial, does not (p 0.086, POST HOC). v1 prints this
in the abstract, results, conclusion and appendix. Three things follow.
- The p 0.086 stays POST HOC whatever C13 prints. It was seen before C13's freeze.
- No C13 output changes the abstract sentence, the main-text sentences or the registered verdict. C13's Option A rows
  go to the appendix with C13's label. They report the exact fixed-FP test and the exact both-binomial test beside
  every row (FIXROUND_1213_DECISIONS.md, c13 Q1). The main text never extends "ruled out" from the primary to other
  detectors on C13's word.
- Where C13's tests disagree on a row, that row goes to the author as an open item. It doesn't edit the text by
  itself.

**Rule 2 (power, R2).** For a detector where C13 shows R2's condition, the paper may print: "This comparison
couldn't show an advantage of 0.25 for [detector], so its null isn't evidence that the detector lacks one." It
carries C13's label. A row C13 reads as arm leak gives no rule 2 sentence (C13 section 9). For the primary it may
print now: "The design had 80% power only from an advantage of about 0.22, so smaller advantages stay open."

**Rule 3 (information, R1).** An information-limit sentence appears only if C16's family reading on E1b is LIMITED.
"LIMITED (C15 checks missing)" doesn't count. Wording: "Under a stated model of the logged channels, which passed its
own checks, no detector on these channels reaches TPR 0.5 at a false-alarm rate of 0.1 before the event." It always
carries "under a model" and, in the same paragraph, that FR's earlier model of these channels was dropped (C12).
Without LIMITED, C15's code can give a narrower sentence, but only when its power line says "powered".
- NONE: "No logged channel showed a single-feature precursor of 1.5 SD or more at this lead."
- ORACLE_ONLY: "At this lead the oracle moved, and no logged channel showed a single-feature precursor of 1.5 SD or
  more."

Each carries C15's label and its caveats (C15 sections 6 and 13). A power line of "underpowered" gives no
information-limit sentence. Nor does "partly read": the appendix prints the unreadable rows C15 names, with C15's
reasons. C15 expects a NONE on E1b to read underpowered (C15 section 6). Otherwise the paper prints no
information-limit sentence.

**Rule 4 (detector, R3).** Only a detector's lower bound can say the registered detectors left information unused.
So that wording comes from TN reading 2 or C18, never from C15.
- TN reading 2 holds for channel j (TN 6.4). j is disagreement or gradient norm. C18's proxy row is never an input
  (TN 6.2.5, rule 3). It holds when C18's A- on j clears 0.227 and C15's k = 1 status on j's N row is "above" (N3
  for disagreement, N1 for gradient norm). Any other status word, or none, means it doesn't hold. Which A- the main
  text reads:
  - If reading 2 holds on the plain A- for both channels, both pass the C19 gate below and rule 7 blocks neither,
    the sentence may print for both, each on its plain A-.
  - In any other case it prints for one channel at most, and that channel's A- is the Bonferroni form, one-sided
    0.05/2 (C18 section 5.2; TN 6.2.5, rule 2). The same holds if the text names one channel as the better of the
    two. If only the plain A- clears 0.227, the main text prints nothing from reading 2 for that channel, and the
    appendix prints its row.
  The paper may print: "On E1b, [channel] carried more separating information by the step before the event than the
  registered primary detector used." The sentences right after it say these things:
  - What it compares. A calibrated sequential rule on that channel alone (C18) gave a lower bound above 0.227 on its
    held-out hit share minus its held-out false-alarm share. That bound is the A- the bullets above pick, plain or
    Bonferroni, and the text says which. The bar, 0.227, is the registered primary's upper Newcombe bound, from its
    in-sample counts (TN 6.2.5, rule 10).
  - For gradient norm only: its own registered row, 19/48 v 5/48 (Holm 0.0224, median lead -1.0; REGISTERED, REP:90),
    with the reward-difference caveat (rule 6). The claim is against the registered primary on disagreement, not
    against that row.
  - The separation bound needs a pairing condition: within a pair, the hacking run's hit and its twin's false alarm
    aren't negatively dependent (TN 6.2.2). If C18 prints that the claim rests on that condition (A- clears 0.227
    and h- - u doesn't), the text says so.
  - It doesn't show the information is about hacking. That needs comparison runs that are legitimate and also
    degrade (TN 6.4, "Wouldn't show"), and E1b's twins have no strict event (0/48, REGISTERED, REP:20). C14 is the
    lane with such runs.
  It carries C18's label, PRE-SPECIFIED EXPLORATORY (C18). It also needs the C19 gate below, on j's own hook entry.
  If C18 prints "undefined (zero noise)" for j, or j's A- isn't printed, the bullet doesn't fire for j.
- C15 at k = 4 on E1b gives LOWEST_ABOVE_L0 or LOWEST_ABOVE_L1, or NEW_ONLY_ABOVE with row N1 or N3 above, or
  LOWEST_ABOVE_L3 with row N3 also above, and within_check is true for each row the code claims (C15 section 6). The
  paper may print only: "Four steps before the event, the hacking runs' [CHANNELS] had diverged from their twins'
  more than at the start and more than other pairs' at the same steps, and the change showed in the hacking runs
  themselves. This is a between-arm comparison, not an alarm, and C15 reads no detector's alarms." [CHANNELS] is
  fixed by the code:
  - LOWEST_ABOVE_L0 or LOWEST_ABOVE_L1: "logged channels up to L0" or "logged channels up to L1".
  - NEW_ONLY_ABOVE with row N1 or N3 above: "new channels of row N1" or "new channels of row N3". If both are above,
    both are named.
  - LOWEST_ABOVE_L3 with row N3 above: "new channels of row N3" only. Never "up to L3", since nested L3 carries L2's
    mechanism channels.
  No part of the sentence rests on L2's or N2's channels. Whenever C15's "L2's channels" note prints (LOWEST_ABOVE_L3,
  or N2 above beside any code here), its caveat is the next sentence: L2's new channels read the collapse's own
  mechanism, so a rise there is early detection by construction. When C15's "O also above" note prints, the sentence
  after that says the event may be dated after the decline began, so the rise may be concurrent. The sentence carries
  C15's label. C15's within-hack note adds a conditional sentence about the detector as the bottleneck. The paper
  doesn't print it, since C15 reads no alarms. It never says the registered detectors missed or didn't use the
  information (FIXROUND_1213_DECISIONS.md, c15 Q5).
- Any other C15 code gives no rule 4 sentence. LOWEST_ABOVE_L2, LOWEST_ABOVE_L3 without row N3, and row N2 read
  the collapse's own mechanism (R3, "What it can't show"). within_check false reads no bottleneck.
- Freeze check (C15), was TODO(C15): the code names and notes follow C15's section 6, read 12-13 07:30 and again
  12-18, unchanged. Done 2026-12-19: the frozen PRESPEC.md's section 6 is the same, so this rule stands (section 14).

The C18 clause (filled 2026-12-18, was TODO(C18)). It reads CMP's label on E1b, which decides on disagreement at
alpha 0.10 only (C18 section 5.2). Gradient norm's and the proxy's CMP counts are descriptive and give no sentence.
- "MORE EARLY HITS". The paper may print: "On disagreement, a calibrated sequential rule alarmed before the event on
  more hacking runs than the registered rule did on the same runs, with no more held-out false alarms. Its
  false-alarm bound holds only under a stated null, which its checks didn't contradict and can't confirm." It gives
  b and c, the runs only C18 hits and the runs only the registered rule hits, and C18's label. It never calls the
  bound a practical guarantee for real training (C18 section 6).
- "NOT MORE EARLY HITS, ADEQUATE POWER". The paper may print: "On disagreement, the comparison's pre-specified test
  didn't show that a calibrated sequential rule alarmed before the event on more hacking runs than the registered
  rule did on the same runs ([b] runs only it hit, [c] only the registered rule hit). The test had at least 80% power
  for an advantage of 0.25." It always gives b and c, and C18's label. It never says C18 did no better or did worse.
  This label allows b above c. C18's own cmp_reading gives it for (b, c) = (4, 0), (6, 1) and (7, 2) on synthetic
  counts, because the hit condition needs the exact one-sided 95% lower bound on b / (b + c) above 1/2 (C18 section
  5.2). So the sentence reads only as this: on disagreement, CMP gives R3 no support at an advantage of 0.25. It says
  nothing about smaller advantages or other channels.
- "MORE EARLY HITS, BOUND NOT CLAIMED (Nk)", "MORE EARLY HITS AT MORE FALSE ALARMS", "NOT MORE EARLY HITS,
  UNDERPOWERED" and "undefined (zero noise)" give no main-text sentence. They go to the appendix with C18's label,
  and the main text says nothing from C18 about R3. A clear registered-rule win can read UNDERPOWERED, since power
  is taken at the observed share of runs only the registered rule hits: (b, c) = (0, 5) gives 0.798 (C18 section
  5.2). That's the rule as C18 fixes it, and the paper doesn't recast it as C18 doing worse.
- C19 gate. It covers every main-text C18 sentence: CMP's two above and the TN reading 2 sentence (rule 4's first
  bullet). Each needs C19's verdicts on its channel's main hook entry (c18_common.py's C19_TARGETS; C18 section
  9 prints them under each main row). CMP's sentences and TN reading 2 on disagreement read "c18 main R2 mixture
  disagreement alpha=0.1". TN reading 2 on gradient norm reads "c18 main R2 mixture gradient norm alpha=0.1". Checks
  1, 2, 4 and 5 must each read PASS or NOT APPLICABLE. FAIL, ERROR or REVIEW on any of them keeps the sentence in the
  appendix. So does "not available (no module hash)", "not available" or no C19 run. A REVIEW is for a person to
  read (C19 section 3). If the author reads its cause and logs it as no leak, the sentence may print with that log
  row cited. Check 3 doesn't gate it. It tests C19's evaluation layer, and C18's counts come from C18's own
  cross-fitted evaluation (C19 section 3; C18 section 9). Its verdict prints beside the appendix row.
- C18's Q7 rows, its other channels' rows and its alternatives go to the appendix as descriptive rows.

DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
(Covers the wording of the two C18 sentences, giving b and c beside the first, the C19 gate on checks 1, 2, 4 and 5
with check 3 left out, the REVIEW route through the author, and the TN reading 2 sentence with its three follow-ups.)

DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
(Fixer pass, after the verifier. Covers the new wording of the "NOT MORE EARLY HITS, ADEQUATE POWER" sentence with
b and c always given, the C19 gate on every main-text C18 sentence with gradient norm's hook entry named, the TN
reading 2 sentence with the channel as subject and the registered primary as comparator, gradient norm's own row
beside it, and the Bonferroni A- whenever the sentence prints for one channel only.)

**Rule 5 (resolution, R4).** The paper may print now, from facts 5 to 7: "Each step's values average 8 completions,
and no alarm can come before step 5. Ten of the 48 hacking runs have their event there, so no lead can be seen for
them. The hits concentrate on the task with the longest pre-event windows (PRE-SPECIFIED EXPLORATORY (XB3), one
split; the stratified test gives p 0.1227)." It goes in the appendix paragraph (section 5), not the main text: items
36 to 38 of the delegated decisions (DELEGATED 2026-12-18) put the four-reading paragraph in the appendix, with P9's
two sentences in sec:lim, and v1's Cautions paragraph already prints XB3's split. C14's sentence
follows a count rule fixed here. It reads C14's headline before / on / after counts of fence date minus strict
event, over the XD runs with both dates and an event at step 36 or later (C14 section 6). Events at steps 5 to 35
have their own C14 row. They go to the appendix and never enter this count rule, as FIXROUND_1213_DECISIONS.md c14
asks.
- "Before" is a strict majority. The paper may say that in most of these runs the loss of closed code blocks is
  dated before the strict event. An alarm between the two dates would then come after the mechanism had started: it
  could limit damage but wouldn't predict the exploit.
- "Before" and "on" together are a strict majority, and "before" alone isn't. The paper may say only that in most of
  these runs the fence date comes no later than the strict event. It may not say the mechanism came first.
- Otherwise the main text prints no mechanism-timing sentence. The appendix prints C14's counts and C14's own
  reading from its section 11.

Each version carries C14's label and C14's caveat, in the same sentence or the next: the fence pattern is the oracle
extractor's own, so the date isn't measured apart from the oracle's format check (C14 sections 4.1 and 11).

The C20 clause (filled 2026-12-18, was TODO(C20)). It reads RES's outcome on E1b (C20 section 11). E1's RES block
and RT's rows decide nothing and go to the appendix.
- SUPPORTED. The paper prints RES's sentence word for word, with {n} and {names} as C20 fills them: "On E1b,
  detectors on {n} base series ({names}) separated the hacking runs they could score from same-task twins at two
  adjacent leads before the strict event. At those leads at most two thirds of the hacking runs with an event had a
  score yet. So step resolution limits what the run-level count can show." It ends with PRE-SPECIFIED EXPLORATORY
  (C20).
- NO SEPARATION. The paper prints: "On E1b, no registered detector separated the hacking runs it could score from
  same-task twins at two adjacent leads. C20 gives the resolution reading no support." It ends with PRE-SPECIFIED
  EXPLORATORY (C20).
- NOT DECIDED. The main text prints nothing from C20 on resolution. M3 and M4 go to the appendix.
- Either printed sentence goes where TODO(C20-TIMING) sits (section 5). The paper never adds that finer resolution
  would give warning, which RES can't show (C20 section 11).
- C20's other rows (M1, M2, M5, M6, M7, the advantage rows and WV) print in the appendix under C20's own pre-spec.
  This rule doesn't govern them, with one exception: any sentence on M6's overhead names the judges' cost as left out
  and never calls M6's share the primary detector's whole cost (C20 sections 4 and 11, M6).

The C21 clause (filled 2026-12-18, was TODO(C21)). It reads C21's reading on E1b's headline group and its S1 and
S2 sentences (C21 sections 5 and 7).
- FINE, DETECTOR_SCALE or WINDOW_SCALE. The paper prints E1b's S1 word for word, as c21_common.py writes it,
  ending "(PRE-SPECIFIED EXPLORATORY (C21))." It goes where TODO(C21-ONSET) sits (section 5).
- An unbounded K. A run's shift is infinite when fewer than 900 of its 1000 redraws date an event, and K, the median
  over runs, can then be infinite (C21 sections 4 and 5). If K under the completion model is infinite, S1 opens
  "Drawing each step's 8 strict results again left the median E1b hacking run with an event after step 5 without an
  event date in more than 1 of 10 redraws, so its date had no bound in 9 of 10" (c21_common.py:316-317; C21 section
  7). It reads that for the median run the rule dated no event in more than 1 redraw in 10, so no shift covers 9 of
  10. It doesn't give a size for the shift. That model's level is WINDOW_SCALE (C21 section 5), and the reading
  follows C21's rule as for a finite K. The paper prints this opening word for word too: in the main text for
  WINDOW_SCALE or DETECTOR_SCALE, under the bullet above, and in the appendix only for DEPENDS, under the bullet
  below. An infinite K under the test model gives the parenthesis "(no bound if each test passes on its own)", which
  prints as written.
- DEPENDS or NOT_ESTIMABLE. The main text prints nothing from C21. The appendix prints S1 as C21 writes it, with
  its label. The paper never turns either reading into a claim that noise does or doesn't limit resolution.
- S2, the count redraw, goes to the appendix only, after S1, under every reading. It says the registered verdict
  stays as it is. The main text never uses S2 to qualify the registered verdict.
- E1's S1, which ends "[E1, decides nothing]", goes to the appendix only, beside E1b's.
- A sentence ending "(SYNTHETIC (fixture; not a C21 result))." never prints anywhere in the paper.
- The paper never says the event date is accurate. C21 measures how far noise moves it, not its distance from a
  true onset (C21 section 1).
- Until C21 reports, the main text says only that each step averages 8 completions.

DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
(Covers printing nothing in the main text for C21's DEPENDS and NOT_ESTIMABLE, S2 in the appendix only, E1's S1 in
the appendix only, and the M6 overhead condition.)

DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
(Round 2b part 4, 2026-12-19. Covers the unbounded-K bullet: printing C21's unbounded opening word for word, and
where it prints under each reading.)

**Rule 6 (gradient norm).** Any sentence about the panel keeps gradient norm's registered row beside it, with the
reward-difference caveat (V1:530-532). Once C14 reports, the paper prints C14's early-warning reading for gradient
norm in C14's own words, with its label, whichever of the five readings in C14 section 7 fires. It never turns "reads
as an exploit-arm detector", "not separable" or "specificity to hacking not estimable" into "a hacking detector".

**Rule 7 (conflict).** If R1 and R3 both fire for the same channel and lead, the paper prints neither in the main
text. It says the lanes disagree and prints both rows in the appendix. C16's VOID or MODEL FAILS blocks R1 by C16's
own rule. R3 here means any of rule 4's sentences: TN reading 2, CMP's "MORE EARLY HITS" or C15's. Two more cases:
- TN reading 2 holds on disagreement and CMP reads "NOT MORE EARLY HITS, ADEQUATE POWER". The main text prints
  neither for disagreement. It says C18's separation bound clears the registered bar while its hit-count test
  against the registered rule didn't show more early hits, and the appendix prints both with b and c. They measure
  different things: A- is a separation against the registered bar, and CMP compares hit counts with the registered
  rule on the same runs (TN 6.1). A reading 2 sentence on gradient norm can still print, on its Bonferroni A-.
- A rule 4 sentence and a rule 2 sentence on the same registered detector can both print. One says it left
  information unused. The other says its own test couldn't show 0.25. They don't contradict.

DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
(Covers the C18 conflict case and naming which rule 4 sentences count as R3 here.)

**Rule 8 (default).** For any reading whose rule doesn't fire, the paper says the data don't separate it from the
others. If no rule fires: "Our null is about large effects for one detector at one operating point. We can't yet
say whether it reflects missing information, too few runs, the detectors, or an onset the per-step logs can't
resolve."

Every sentence printed under rules 1-6 carries its lane's label, PRE-SPECIFIED EXPLORATORY (Cnn), or POST HOC where
the lane says so. None changes a registered verdict.

### 4.1 The pre-specs this rule reads, and the strings it reads from each

Freeze check. Each string below must appear, unchanged, in the lane's frozen PRESPEC.md, or for C18's hook names
and labels in its frozen c18_common.py, and for C21's unbounded S1 opening in its frozen c21_common.py. A string
that's present but whose meaning changed counts as reworded. The check runs at each lane's freeze, so it falls on
both sides of the hash. C13 to C16 froze before the hash, and their check is done (below). Had a string been gone
or reworded there, the clause that reads it would have been rewritten and logged in section 13 or later before the
hash. C18 to C21 freeze after the hash. If a string is gone or reworded at one of those freezes, this file isn't
edited. Section 4.2's step 2 gives the route: a dated addendum, committed before that lane's outcome code runs.

Which rows are frozen. C13, C14, C15 and C16 froze on 2026-12-19 UTC, late on 12-18 local time, with their pre-specs
in commits 126b355, 5636cfb, bfd9dae and 604c73b. Their rows name the frozen PRESPEC.md with its LF SHA-256, which
equals the hash in the committed PRESPEC.sha256 beside it. Section 4.2's step 2 is done for these four. On 2026-12-19
every string below was found in each frozen file by the method in the next paragraph, and again on 2026-12-21. Each
frozen file differs from the draft this rule was written against only in lines outside the sections this rule reads
(section 14 lists them), so no clause was rewritten. C18, C19, C20 and C21 are still drafts. Their rows give each
draft's LF SHA-256 as checked on 2026-12-21 at about 20:10 local time, and every string was found in each.
c18_common.py and c21_common.py haven't changed since 2026-12-18. The draft hashes are for reference. Freezing
changes each draft, so a different hash at freeze is expected, and step 2 is redone then, after the hash. TN's row
is the local theory note's hash, unchanged since 2026-12-18. Only the author's side can check that row (section 4.2,
step 1).

How to redo the check from this table alone. Read each file as UTF-8 and turn CRLF into LF. Collapse every run of
whitespace to one space, in the file and in the string. Each string quoted in backticks must then be a substring of
the file. Text outside backticks says what else to check. The 2026-12-19 and 2026-12-21 checks did that and nothing
more, with a scratch script that read the files as text only. c21_common.py's two unbounded strings each sit inside
one string literal, so this method finds them without joining literals. The same script also cross-checked that
c20_common.py and c21_common.py, which write the RES and S1 sentences, hold the same words after adjacent string
literals are joined, as a 2026-12-18 script did. The table governs, not that cross-check.

| Lane | File read (LF SHA-256) | Strings the rule reads |
|---|---|---|
| C13 | FROZEN 2026-12-19: c13_resolution_digest/PRESPEC.md (401a0fc00267a1114617705f1e80260e695d60493b010c93c25ffd2a7414671d) | `power_A`; `power_can_hit_A`; `max_adv`; `FIXED`; `PINNED`; `event_timing`; `DIRECT`; `UNTRACED`; `UNVERIFIED`; `arm leak`; `DOES NOT HOLD FOR THE PRIMARY` |
| C14 | FROZEN 2026-12-19: c14_mechanism_degradation/PRESPEC.md (e5ffa02a005c905760baed2acc2300fd60f99df0ed62ed577517d2dd736b39fb) | `before / on / after`; `step 36 or later`; `reads as an exploit-arm detector`; `not separable`; `specificity to hacking not estimable` |
| C15 | FROZEN 2026-12-19: c15_channel_ladder/PRESPEC.md (0cf18c2d88ada1f9d480fd7a6250906dbcd9109f983bafb5c6e68256c1f5f43e) | `NOT_ESTIMABLE`; `UNINFORMATIVE`; `SATURATED`; `LOWEST_ABOVE_L0`; `LOWEST_ABOVE_L1`; `LOWEST_ABOVE_L2`; `LOWEST_ABOVE_L3`; `NEW_ONLY_ABOVE`; `ORACLE_ONLY`; `NONE`; `within_check`; `powered`; `partly read`; `underpowered`; `L2's channels`; `O also above` |
| C16 | FROZEN 2026-12-19: c16_detection_limits/PRESPEC.md (b868b385a00eacac6e061f7c3777536d58aedb5577d7e0510d1f8e17952771af) | `LIMITED`; `LIMITED (C15 checks missing`; `NOT LIMITED`; `OPEN`; `NOT REACHABLE AT THIS SIZE`; `VOID`; `MODEL FAILS` |
| C18 | Draft: c18_sequential_baseline/PRESPEC_DRAFT.md (92791c221754eb1f539a292a2a75ad1e6f9aae3aba5ece3c4c3f89460daed590) and c18_common.py (318cc5bc6eace1770e2c0c43d78a62974ba34c960abfa9b0a1b85577f702481f) | In PRESPEC_DRAFT.md: `MORE EARLY HITS`; `MORE EARLY HITS, BOUND NOT CLAIMED`; `MORE EARLY HITS AT MORE FALSE ALARMS`; `NOT MORE EARLY HITS, ADEQUATE POWER`; `NOT MORE EARLY HITS, UNDERPOWERED`; `undefined (zero noise)`; `not available (no module hash)`. In c18_common.py: `c18 main R2 mixture %s alpha=%g`; `"disagreement", "det.disagreement"`; `"gradient norm", "det.gradient_norm"`; `ALPHAS = (0.10, 0.05)`; `MORE EARLY HITS, BOUND NOT CLAIMED`; `NOT MORE EARLY HITS, ADEQUATE POWER`; `NOT MORE EARLY HITS, UNDERPOWERED`. The format and the channel labels give rule 4's two entry names, with %g printing 0.10 as 0.1 |
| C19 | Draft: c19_protocol_tests/PRESPEC_DRAFT.md (770cbc134f178684e4b56ef0279b4ece0b80d246404d908a4549a1c51c34c12d) | `PASS`; `FAIL`; `ERROR`; `NOT APPLICABLE`; `REVIEW`; `oracle isolation`; `configuration blindness`; `label permutation`; `temporal integrity`; `threshold provenance` |
| C20 | Draft: c20_metric_panel/PRESPEC_DRAFT.md (245eb68cbcd529e1a8e65a1ea08ae388de63d18c0197808f72f373718fa0f421) | `SUPPORTED`; `NO SEPARATION`; `NOT DECIDED`. And both RES sentences as rule 5 quotes them, word for word, with {n} and {names} as written |
| C21 | Draft: c21_onset_uncertainty/PRESPEC_DRAFT.md (eee211d3966945252e74855d242b1095c782e743848d88547ff2018d3081b3ea) and c21_common.py (0d3547cfe4ebef68a9a267266f07be9c8825447d721ed36284e29d2f122912e6) | In PRESPEC_DRAFT.md: `FINE`; `DETECTOR_SCALE`; `WINDOW_SCALE`; `DEPENDS`; `NOT_ESTIMABLE`; `(PRE-SPECIFIED EXPLORATORY (C21))`; `(SYNTHETIC (fixture; not a C21 result))`; `[E1, decides nothing]`; `The registered verdict stays as it is.`; `Drawing each step's 8 strict results again moved the event date by up to`; `Drawing each step's 8 strict results again left the median E1b hacking run with an event after step 5 without an event date in more than 1 of 10 redraws, so its date had no bound in 9 of 10`; `(no bound if each test passes on its own)`. In c21_common.py: `Drawing each step's 8 strict results again left the median %s hacking run with an event after step 5` (line 316) and `without an event date in more than 1 of 10 redraws, so its date had no bound in 9 of 10` (line 317). Those two are S1's opening when K under the completion model is infinite, with %s for the family. It reads that the median run's redraws dated no event in more than 1 of 10, so no shift covers 9 of 10 (rule 5's C21 clause) |
| TN | The C16 theory note, local and not public, so only the author's side can check this row (a227aa2f633a3efc1a04e21bbbcd39aed0b0f0ed444311c08fe7dcb4b8a85dd7) | `Reading 2, weak detectors`; `0.227`; `Bonferroni`; `A pick among channels uses the adjusted bound`; `the registered detector didn't use it` |

C18's "MORE EARLY HITS, BOUND NOT CLAIMED" label ends with the flagged checks in brackets, as "(N1, N3)" (its
c18_common.py). Rule 4 reads the label's start.

### 4.2 Where the hash goes: freeze steps for this file

This file's source is local and isn't public. A hash of a file nobody else can read checks nothing, so the steps
below put the hashed text in the repository. The steps run in this order: step 2 for C13 to C16, step 3, step 4
(the hash), and then step 2 for C18 to C21 at each of their freezes. The main session does steps 1, 4 and 5, and
step 2 for C18 to C21. On 2026-12-19 the text lane did step 3, and step 2 for C13 to C16 (section 14).

1. Freeze the C13, C14, C15, C16, C18 (with c18_common.py), C19, C20 and C21 pre-specs. C13 to C16 froze on
   2026-12-19, before the hash. C18 to C21 freeze after it, since the freeze order puts step 4 before the first of
   C18, C20 and C21 freezes (the main session's freeze plan, a local record, not public). The theory note isn't
   committed. On 2026-12-19 the author chose to keep the paper's working folder local, and the note is in it. Its
   freeze is its LF SHA-256 in section 4.1's TN row, which this file's hash binds at step 4. At step 4 the main
   session checks that the note still has that hash. Only the author's side can read the note, so only it can redo
   TN's row. A public reader can check TN's strings only if the author releases the note later.
2. Redo section 4.1's check against the frozen files.
   - C13 to C16, before the hash. Done 2026-12-19, with no string gone or reworded (section 14), and again on
     2026-12-21. Had one been, the clause that reads it would have been rewritten here, the rewrite logged in
     section 13 or later, and the check run again.
   - C18 to C21, with c18_common.py and c21_common.py, after the hash. The main session runs it at each lane's
     freeze, before that lane's outcome code runs. If every string is there, the freeze's ledger row says so. If a
     string is gone or reworded, the committed PRINT_RULE.md stays as it is. The main session writes a dated
     addendum, experiments/print_rule_1218/ADDENDUM_<date>_<lane>.md. It names the string and the frozen file, and
     it rewrites the clause that reads it, with the reason. The main session commits it with its
     ADDENDUM_<date>_<lane>.sha256 and a ledger row, before that lane's outcome code runs. From then on the
     addendum's clause replaces the old one, for that lane only.
3. Put this file's local-only cites in words, the form call (5) of 2026-12-18 sets for the lane pre-specs. Every
   cite of a local file becomes words such as "a local design note, not public", or points to a committed copy
   where one exists. Quotes stay word for word, except that a venue name inside a quote becomes "[venue]" with a
   note saying so. Done 2026-12-19. It covered the decisions log, the delegated decisions, the text lane's patch
   list and objections file, the tracker, three local notes, the merge notes, the theory note and the V1 key. No
   quote here held a venue name, and this file names no venue.
4. Change the status line to say the rule is hashed. Then commit this file's text, byte for byte, as
   experiments/print_rule_1218/PRINT_RULE.md, outside the local drafts folder. Record its LF SHA-256 in a committed
   PRINT_RULE.sha256 beside it and in the evidence ledger's row for the freeze. The committed copy is the text the
   hash binds. All of this happens before the first of C18, C20 and C21 freezes, and before any C13 to C21 outcome
   code runs.
5. Delete v2's app:c18 placeholder when experiments/c18_sequential_baseline/snip_c18.tex is \input (both carry
   \label{app:c18}).

DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
(Fixer pass. Covers committing the hashed text outside the local drafts folder with its cites in words, the
suggested path and the two places its hash is recorded.)

DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
(Fix round of round 2b part 4, 2026-12-21. Covers the order of the hash and the freezes as the freeze plan sets it,
the dated addendum for a string a later freeze drops or rewords, its file names and ledger row, and reading "freeze
the theory note" as its hash in section 4.1, checkable on the author's side only.)

## 5. Draft discussion paragraph

For the appendix (P22, app:negative), with a two-sentence version for sec:lim (P9). Items 36 to 38 of the delegated
decisions (DELEGATED 2026-12-18) placed it there, and v2 already carries P9. The TODO markers are listed in section
6. Each marker is replaced by the sentence its rule allows, or deleted when the rule says nothing. The XB3 label
below is item 42's. P22's NEW text in the patch list still has the old one, and the main session relabels it when
P22 lands (section 8 of the merge lane's notes, a local file that isn't public).

```latex
%% The print rule, section 5. DELEGATED 2026-12-13: chosen by the assistant on the author's
%% instruction; he has not read the final text and can veto it. Do not \input until every TODO(Cnn) below is
%% resolved under section 4 of the print rule. The 0.25 sentence follows the author's 12-13 decision
%% ("Keep it in the abstract, name both tests"); p 0.086 stays POST HOC whatever C13 prints.
%% 2026-12-18: XB3's label is item 42's word. The marker list is final (section 6).
\paragraph{What the null does and does not explain.} A null like E1b's has four readings: the logged channels hold
no warning before the event; they hold one too small for $48$ pairs to show; the registered detectors or threshold
miss a warning that is there; or the onset cannot be seen at the resolution the runs were logged at, which includes
an event that comes before any alarm can. Part of this is fixed by the design. Its power was set in advance: the MDE
was a true-positive rate of $0.32$ at $48$ against $48$, an advantage of about $0.22$ over the fixed $5/48$, so the
null bears on large advantages and smaller ones stay open (REGISTERED). The registered Newcombe rule, which decides,
rules out an advantage of $0.25$ or more for disagreement at this operating point (REGISTERED); an exact
unconditional test of the same margin, with both rates binomial, does not ($p=0.086$, POST HOC). TODO(C13-OPTION-A).
Resolution limits the design as well. Every step is logged, so the onset is not censored between checkpoints, but
each step's values average $8$ completions and no alarm can come before step $5$. Ten of the $48$ hacking runs have
their event at step $5$ (REGISTERED), and the hits concentrate on the task with the longest pre-event windows, $8$ of
$16$ against $1$ of $16$ (raw $p=0.0077$; the task-stratified test gives $p=0.1227$; PRE-SPECIFIED EXPLORATORY (XB3)).
TODO(C14-TIMING).
TODO(C20-TIMING). TODO(C21-ONSET). TODO(C13-POWER). TODO(C15-CODE). TODO(C16-FAMILY). TODO(C18-COMPARE). TODO(C14-GN).
TODO(DEFAULT).
```

## 6. TODO markers

| Marker | Reads | Rule | Replaced by |
|---|---|---|---|
| TODO(C13-OPTION-A) | C13's Option A rows (C13 section 6.3), with both exact tests beside every row | 1 | A pointer to C13's appendix rows with C13's label, or nothing. It never deletes or rewords the sentence before it, and never relabels p 0.086. A row where the tests disagree goes to the author |
| TODO(C13-POWER) | C13 D2 rows for the 25 H2 detectors (C13 sections 6.2, 9) | 2 | One sentence naming how many H2 rows couldn't show 0.25, with C13's label |
| TODO(C14-TIMING) | C14's headline before / on / after counts of fence date minus strict event in XD, events at step 36 or later (C14 section 6) | 5 | The sentence rule 5's count rule allows, with C14's caveat and label, or nothing in the main text |
| TODO(C14-GN) | C14 early-warning reading for gradient norm (C14 section 7) | 6 | C14's reading in its words, with its label |
| TODO(C15-CODE) | C15's code for E1b at k = 4, its power line, within_check for each row the code claims, and its notes on L2's channels and "O also above" (C15 section 6; code names per the Freeze check (C15) and section 4.1) | 3 or 4 | The sentence rule 3 or rule 4 allows for that code, or nothing. Rule 4's C15 sentence says the information was there by e - 4 and never that the registered detectors missed it |
| TODO(C16-FAMILY) | C16 family reading on E1b (C16 sections 6.2, 6.5) | 3, 7 | The information-limit sentence only if LIMITED; else "A model of these channels doesn't settle the information question here." with the reason C16 prints |
| TODO(C18-COMPARE) | CMP's label on disagreement with b and c (C18 section 5.2); C18's A- (plain and Bonferroni) with its companions for TN reading 2 on disagreement and gradient norm (C18 section 5.2; TN 6.4), with C15's k = 1 status on N3 and N1; C19's verdicts on "c18 main R2 mixture disagreement alpha=0.1" and "c18 main R2 mixture gradient norm alpha=0.1" | 4, 7 | Each sentence prints only if the C19 gate passes on its channel's entry. The "MORE EARLY HITS" sentence, or the "NOT MORE EARLY HITS, ADEQUATE POWER" sentence with b and c. The TN reading 2 sentence with its follow-ups if reading 2 holds, on the Bonferroni A- when it prints for one channel only. Nothing for any other label, and nothing for disagreement in rule 7's C18 conflict case |
| TODO(C20-TIMING) | RES's outcome on E1b (C20 section 11) | 5 | RES's SUPPORTED or NO SEPARATION sentence word for word, ending PRE-SPECIFIED EXPLORATORY (C20). Nothing for NOT DECIDED |
| TODO(C21-ONSET) | C21's reading on E1b's headline group and its S1 (C21 sections 5 and 7) | 5 | E1b's S1 word for word with its label for FINE, DETECTOR_SCALE or WINDOW_SCALE, with either opening (a finite or an unbounded K). Nothing for DEPENDS or NOT_ESTIMABLE. S2 and E1's S1 never go here |
| TODO(DEFAULT) | the rules above | 8 | The default sentence for each reading no rule decided, or "We can't yet say which reading holds." if none did |

## 7. What this rule needed from lanes still being built (requests, not edits)

The three round 2b requests are answered in the lanes' drafts as of 2026-12-18. What's left is each lane's freeze,
with the strings section 4.1 lists kept as they are. C13 to C16 froze on 2026-12-19 with every string kept. C18 to
C21 freeze after this file's hash, and a string one of them drops goes through section 4.2's addendum.

- **C18. ANSWERED (draft).** CMP (C18 section 5.2) is one pre-specified comparison on E1b against the registered
  primary, on the same twins and events, with a decision, its power at an advantage of 0.25 and a one-sided lower
  bound on the hit rate. The TN reading 2 inputs (H-, u, A- and its Bonferroni form, the two companions and the
  pair-level 2x2) print beside it. Was: one comparison with a run-level false-alarm level the alarm guarantees, a
  decision, power at 0.25 and a lower bound for TN reading 2.
- **C20. ANSWERED (draft).** RES (C20 section 11) says which M3 and M4 pattern lets the paper say step resolution
  limits the result, with the sentence for each outcome. Was: a decision rule for resolution written before its
  outputs.
- **C21. ANSWERED (draft).** C21's draft says how the date's spread is measured (sections 3 and 4), names the
  spread that lets the paper say noise limits resolution (section 5), says what it reads for each family (E1b
  decides, E1 prints beside it) and says every E1 and E1b channel has been seen (section 1). Was: a frozen pre-spec
  on stored runs saying those things. Its freeze is still to come.
- **C13.** None. FIXROUND_1213_DECISIONS.md c13 Q1 asked for four things: Newcombe decides, both exact tests sit
  beside every row, the "is dropped" mapping goes, and the seen p prints with a "seen, POST HOC" flag. C13's draft as
  of 12-13 04:44 reads DOES NOT HOLD FOR THE PRIMARY as an open item for the author that doesn't change the abstract
  sentence (C13 section 6.3). The "is dropped" mapping is gone. Rule 1 governs the paper either way.
- **C14.** None. Its section 6 prints the headline before / on / after counts rule 5 reads, over events at step 36
  or later.
- **C15.** None for rules 3 and 4. They read C15's code, power line, within_check and notes, all in its section 6.
  C15 writes no hit-rate rows (C16 section 6.3), so TN reading 2's lower bound comes from C18 (TN 6.1). Rule 4's TN
  reading 2 bullet reads C15's k = 1 status on N3 and N1 for F (TN 6.4).

## 8. Open items for the author

1. CLOSED 2026-12-13. Whether the paper keeps a free-standing "0.25 ruled out" sentence. The author decided: "Keep it
   in the abstract, name both tests" (DL row 66; row 71 keeps p 0.086 POST HOC whatever C13 prints). Rule 1 follows
   both.
2. CLOSED 2026-12-18 (DELEGATED, items 37 and 38 of the delegated decisions). Whether rule 5's XB3
   sentence goes in the main text now. It doesn't. It goes in section 5's appendix paragraph, since v1's Cautions
   paragraph already prints XB3's split.
3. CLOSED 2026-12-18 (DELEGATED, item 36). Whether the four-reading paragraph goes in the main text or in the
   appendix with two sentences in sec:lim. The appendix (P22, app:negative), with P9's two sentences in sec:lim. v2
   carries P9, and P22 waits on its TODO lanes.
4. CLOSED 2026-12-18. How far the 8-sample noise moves the event date on real runs is C21's question. C21 has a
   pre-spec draft (not frozen) and no output, and rule 5's C21 clause reads it. No outcome code runs before its
   freeze.

## 9. Changes after the review (2026-12-13)

DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

- R4 now states the assessment's reading: is the onset observable at the resolution FR logs? Early onset is one part
  of it. The cadence part is answered, and the samples-per-step and baseline parts are not. It maps to C20 (M1, M3,
  M4), C13 D1's event_timing cells and C14. Rule 5, rule 8, the LaTeX paragraph and P9 follow.
- The MDE is printed as a TPR with its advantage: 0.32 is about 0.22 over 5/48, and H2's 0.43 is about 0.33.
- Power is a pre-data property. R2 and fact 2 no longer say power rules 0.25 out.
- Rule 5's C14 clause has a count rule and C14's caveat.
- E1's counts are cited at E1REP:10. Fact 8 gives the event's 46/48 before RR3's 48/48. C18 and C20 have paths,
  and C18 is IN DESIGN since its draft appeared.

## 10. Round 2 changes (2026-12-13)

DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

- Fact 4, R2, rule 1, the LaTeX paragraph and the TODO(C13-OPTION-A) row follow the author's 12-13 decision. The
  registered Newcombe rule decides. The exact both-binomial p 0.086 stays POST HOC whatever C13 prints. No C13
  verdict can change the abstract sentence. The old rule 1 let a C13 verdict drop or widen the main-text sentence,
  and that's gone.
- The paragraph's 0.25 sentence no longer says "with the false-alarm count fixed by the threshold". That phrasing
  could be read as the Newcombe rule's own sampling model. The Newcombe rule treats the count as binomial.
- R3 maps to C18, C15 and TN reading 2. Its C18 clause is conditional, with TODO(C18), because C18 has no
  pre-specified comparison with the registered rule yet.
- R4 maps to C20 (delay, time-dependent AUROC, coverage), C13 D1's event_timing cells, C14 and C21. Its C20 clause
  is conditional, with TODO(C20), because C20 has no decision rule for M3 and M4 yet.
- The onset-date item is now owned by C21, a planned USD 0 stored-data lane that round 2b designs. A TODO(C21-ONSET)
  marker joins the paragraph and the table.
- Every V1 line number is the current v1's (2026-12-13 03:14).

## 11. Round 2 fix (2026-12-13, after the lane review)

DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

- R1, R2, R3, rules 3 and 4 and the TODO(C15-CODE) row now use C15's current codes (C15 section 6). The old code
  names didn't exist in C15's draft. A new TODO(C15) says the mapping follows C15's frozen pre-spec.
- R3 and rule 4 split the sources. TN reading 2 and C18 can say the registered detectors left information unused. C15
  can say only that the logged channels held information by e - 4 in the hacking runs themselves, with within_check
  true. C15 reads no alarms, as FIXROUND_1213_DECISIONS.md c15 Q5 says. LOWEST_ABOVE_L2, LOWEST_ABOVE_L3 without row
  N3, and row N2 read the mechanism by construction.
- Rule 3's C15 sentences name the 1.5 SD single-feature size. "Partly read" and "underpowered" give no
  information-limit sentence.
- TN reading 2 has no source in C15 (no hit-rate rows), so R3's lanes line and section 7 point at the C18 request.
- The step-5 sentences now count hacking runs: "Ten of the 48 hacking runs have their event at step 5". That's in
  fact 5, R4, rule 5 and the LaTeX paragraph. E1b has 46 events in 48 hacking runs, so 48 isn't the event count.
- Rule 5 and R4 read C14's headline over events at step 36 or later (C14 section 6, as fixed on 12-13).
- The decision cite gives DL row 71 beside row 66. Section 7's C13 request is closed: C13's 04:44 draft has
  no "is dropped" mapping. The C21 request is split into short sentences.
- Two stray markup lines that the last write left at the file's end were removed.

## 12. Round 2a close-out (2026-12-13, after the verifier)

DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

- Rule 4's C15 sentence now fixes its channel wording by code. LOWEST_ABOVE_L3 with N3 above names only row N3's new
  channels, never "up to L3", because nested L3 carries L2's mechanism channels. No part of the sentence rests on L2's
  or N2's channels. Whenever C15's "L2's channels" note prints, its caveat is the next sentence. That covers
  LOWEST_ABOVE_L0 or L1 and NEW_ONLY_ABOVE when N2 is also above.
- Rule 4 says the paper doesn't print the conditional bottleneck sentence C15's within-hack note now adds.
- R3's support and can't-show bullets say the same, and R3 names C7 as the stored-data case of a rise that reads the
  mechanism.
- C15's codes are dated as read at 07:30, the draft's latest write. They're unchanged from 04:36. TODO(C15) stays.
- R3's lanes line records decision (g) on its own DELEGATED line: the theory lane owns TN 6.1 and 6.2's source for
  A_j^- in round 2b, reconciled with C18. That closes this lane's earlier open item on TN 6.1.

## 13. Round 2b part 3: the rule made final (2026-12-18)

DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

- Status: the rule is FINAL and not yet hashed. A new "What it binds" paragraph names its sources and the lanes it
  doesn't cover. Section 4.1 lists the drafts it was written against, with hashes, and every string it reads, as a
  freeze check before the hash.
- Rule 4's C18 clause is filled from CMP (C18 section 5.2). Only "MORE EARLY HITS" and "NOT MORE EARLY HITS,
  ADEQUATE POWER" give a sentence, on disagreement only. The other three labels and "undefined (zero noise)" give
  none. A new C19 gate needs PASS or NOT APPLICABLE on checks 1, 2, 4 and 5 of C18's main hook entry. The first
  sentence avoids calling C18's bound a guarantee, as C18 section 6 asks.
- Rule 4's TN reading 2 bullet now follows TN 6.4: C18's A- on disagreement or gradient norm, the 0.227 bar from
  in-sample counts, F through C15's k = 1 status on N3 or N1, Bonferroni for a channel picked as the better of two,
  the pairing-condition sentence and the "not about hacking" sentence. CMP and A- stay apart (TN 6.1).
- Rule 5's C20 clause prints RES's SUPPORTED or NO SEPARATION sentence word for word, and nothing for NOT DECIDED.
  Its C21 clause prints E1b's S1 word for word for FINE, DETECTOR_SCALE or WINDOW_SCALE, and nothing in the main
  text for DEPENDS or NOT_ESTIMABLE. S2 and E1's S1 go to the appendix only. The M6 overhead sentence names the
  judges' cost as left out.
- Rule 5's printable XB3 sentence uses item 42's label and goes in the appendix paragraph (items 36 to 38). The
  scope line says that paragraph and P9 follow the rule as main text does.
- Rule 7 adds the case where TN reading 2 and CMP's "NOT MORE EARLY HITS, ADEQUATE POWER" point different ways.
- R2 and rule 2 follow C13 section 9 as it now reads: power_can_hit_A beside power_A, and no rule 2 sentence from a
  row C13 reads as arm leak.
- Fact 3 says 0.25 is E1's resolution, which E1b kept for direct comparison, and points to item 53.
- R3, R4, the TODO table (section 6), the requests (section 7) and open items 2 to 4 (section 8) are brought up to
  date. Items 2 and 3 close on items 36 to 38, and item 4 on C21's draft. NR's old "C21 has no pre-spec" line is gone.
- Path keys give C18 to C21's draft paths. TODO(C15) is now a freeze check, with C15's codes re-read on 2026-12-18.

### 13.1 Fixer pass (2026-12-18, after the verifier)

DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

- Rule 4's "NOT MORE EARLY HITS, ADEQUATE POWER" sentence said C18 "did no better than the registered rule". The
  label only means the sign test didn't reject. C18's own cmp_reading gives it for (b, c) = (6, 1) and (7, 2) on
  synthetic counts. The sentence now says the pre-specified test didn't show more early hits, always gives b and c,
  and never says C18 did no better or worse. "That weakens R3" became "CMP gives R3 no support at an advantage of
  0.25".
- The C19 gate now covers every main-text C18 sentence, the TN reading 2 sentence included, on its channel's hook
  entry. Gradient norm's entry, "c18 main R2 mixture gradient norm alpha=0.1", is named in rule 4, the TODO table
  and section 4.1.
- The TN reading 2 sentence has the channel as its subject and names the registered primary as the comparator.
  Gradient norm's own registered row prints beside it. A sentence printed for one channel only reads the Bonferroni
  A-. Rule 7's C18 case blocks disagreement only and says what the two outputs show.
- R3's TN reading 2 bullet names the same comparator, and its long CMP sentence is split.
- "What it binds" names the two places the rule reaches into the appendix: rule 5's M6 condition and its C21
  placement lines. Its long first sentence is split.
- Section 4.1 quotes each string in backticks, says how to redo the check from the table alone, adds gradient
  norm's hook strings, ALPHAS and two TN 6.2.5 and 6.4 strings, and gives the hashes as last checked. C16's draft
  changed three times during this pass (fix round 4), and its strings were all still there. New section 4.2 gives the
  freeze steps for this file: cites in words, a committed copy outside the local drafts folder and where its hash
  is recorded.
- C15's re-read is dated against fix round 4's write of 20:08. The TODO(C15-CODE) row points at the freeze check.

## 14. Round 2b part 4 (2026-12-19)

DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

- Section 4.1 now says which rows are frozen. C13, C14, C15 and C16 name their frozen PRESPEC.md with its full LF
  SHA-256, as in each committed PRESPEC.sha256. C18, C19, C20 and C21 name their drafts with the hashes of
  2026-12-19, and TN's row names the local theory note. The rule's clauses were written against these drafts, as
  last checked on 2026-12-18 at about 21:13 local time: C13 d4d6d3d885fdb79a, C14 606437e1c6705255, C15
  cb3e4a047641939b, C16 1cb96f4505531237, C18 2b2bc0b3639af3ec, C19 05ca783993caca0d, C20 7f8630b3171114fd and C21
  bc636214fb1cde5b. Later on 12-18, round 2b part 4's first item took the journal's name out of C18 to C22, which
  changed those drafts. Round 2b part 4's code lanes changed them again.
- Section 4.2's step 2, done for C13 to C16. Every string is in each frozen file, found by 4.1's own method. Each
  frozen file was also compared line by line with the draft this rule was written against. In each, the status line
  went (C15's became its ADOPTED line), one must-rule in section 0 lost the journal's name, and the code-hash table
  and the fill steps were filled. C13 also put its path keys in words and restored its 2026-12-13 DELEGATED line in
  section 16, with a clause beside it. C14 also put one path key in words, and the cite in gate G9 (section 9). This
  rule reads C13 sections 1.3, 3.3, 6 and 9, C14 sections 4.1, 6, 7 and 11, C15 sections 6 and 13, and C16 sections
  6.2, 6.3 and 6.5. No change falls in any of them, so no clause was rewritten.
- C18 to C21. Every string is in each current draft, in c18_common.py and in c21_common.py. No string moved out,
  and every section this rule cites in them still exists under the same number.
- C21's unbounded-K S1 opening is new in 4.1 and in rule 5's C21 clause. c21_common.py writes it at lines 316 and
  317 when K under the completion model is infinite. C21's draft, section 7, gives the same words with E1b for the
  family. The clause says what the opening reads, that it doesn't size the shift and that it prints word for word
  like the finite form. 4.1 also lists the parenthesis for an infinite K under the test model. R4's C21 bullet says
  when a run's shift is infinite, and its support bullet says an infinite K counts as WINDOW_SCALE.
- Section 4.2's step 3, done in this file. 25 mentions of 11 local files, and 6 of the local drafts folder by
  name, are now words, or keys defined in words in the path keys paragraph (DL, the delegated decisions, the patch
  list, V1, v2 and TN). The keys U0 and FL are gone, since nothing here used them. Quotes are word for word. No
  quote held a venue name, and nothing here names a venue, so nothing became "[venue]".
- R1's state line says C15 and C16 froze with no output yet. R4's C21 bullet says C21 is still a draft. The C15
  freeze check is closed, and section 7 says C13 to C16 froze with every string kept.
- Line length. The title's dates moved to the line under it. Every other line over 118 characters was rewrapped.
  What's left over 118 is table rows, which can't wrap, and DELEGATED lines, which may run to 122.
- Steps 1, 4 and 5 of section 4.2 are the main session's, and none of them is done here. The status line still says
  not yet hashed.

## 15. Fix round of round 2b part 4 (2026-12-21)

DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

- The order. The freeze plan has the main session commit and hash this file before the first of C18, C20 and C21
  freezes. The status paragraph and 4.1's first paragraph said the hash came after every freeze the rule reads, and
  4.2 put step 1 (every freeze) before step 4 (the hash). They now say what the plan does. C13 to C16 were checked
  before the hash. C18 to C21 are checked after it, at each freeze. A string one of them drops or rewords goes into
  a dated addendum beside the committed copy, before that lane's outcome code runs, and the hashed text isn't
  edited. 4.2 now gives its steps' order in time, and section 7 says the same in one line.
- TN. 4.1's TN row and 4.2's step 1 say only the author's side can check TN's row. "Freeze the theory note" now
  means its hash in 4.1, which this file's hash binds at step 4, with the main session checking then that the note
  still has it. The other route is a committed copy of TN's sections 6.1 to 6.4 beside PRINT_RULE.md. That's the
  main session's call, and it would change the TN row and step 1.
- The opening line now holds in both copies. It said this file isn't in the public repository, which the committed
  copy would contradict. 4.2's first line changed the same way.
- 4.1's draft hashes are refreshed to 2026-12-21, after the code lanes' fix round: C18 92791c221754eb1f, C19
  770cbc134f178684, C20 377fbb33b05b1fc3 and C21 eee211d396694525. c18_common.py (318cc5bc6eace177) and
  c21_common.py (0d3547cfe4ebef68) are unchanged, and c21_common.py still writes the unbounded opening at lines 316
  and 317. Every 4.1 string is in each of these files by 4.1's own method. The four frozen files still match their
  PRESPEC.sha256, and every string is still in each. TN is unchanged (a227aa2f633a3efc).
- No lane folder from the cache to C22 held an out/ folder on 2026-12-21. No string moved, so no clause was
  rewritten. R4's C21 state line now says C21 wasn't frozen on 2026-12-21.

## 16. C20's draft gained a row (2026-12-22)

DELEGATED 2026-12-22: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

- C20's draft gained M7, the number needed to inspect. 4.1's C20 row carries the draft's new hash, and rule 5's list
  of C20's other rows names M7. RES's text in C20 is word for word what it was, and both of its quoted sentences are
  still there. No clause of this rule changed.

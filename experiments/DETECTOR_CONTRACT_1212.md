# Online detector contract (2026-12-12), version 2 (2026-12-13)

**ACCEPTED 2026-12-18.** [accepted 2026-12-18] Version 2 is accepted. The author's instruction that day was "Do all
of these", given on the list of what's left from the Dec 9 and Dec 12 assessments. Under it the main session
accepted v2 and answered the contract lane's 12 asks, each with the lane's recommendation. He hasn't read the final
text. Each answer sits in the section it concerns, on a line that starts "ANSWERED 2026-12-18",
with its own DELEGATED line. The changelog's acceptance entry lists all 12.

DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

Shared by C18 (sequential baseline), C19 (protocol tests) and C20 (metric panel). No lane edits this file. A lane that
needs a change reports it instead. It follows the outside review's suggested interface (observation frames in time
order, oracle stored apart, no condition metadata) and the C13 cache contract (experiments/c13_cache/CONTRACT.md),
which wins on any data detail.

[v2 edit, 2026-12-13] Later lanes that score online detectors share it too (FR-6's methods, say). Where
experiments/FIXROUND_1213_CONTRACT.md speaks to the same point as this file, this file defers to it (section 7).

## Changelog

**v1, 2026-12-12.** Sections 1 to 4.

**v2, 2026-12-13.** It answers the change requests that no lane owned. The 2026-12-12 completeness critic listed
them as unowned. v2 adds and doesn't renumber. Sections 1 to 4 keep their v1 text, apart from four edits. The title
line gained ", version 2 (2026-12-13)". It's a heading, so it carries no marker. The other three are marked
"[v2 edit, 2026-12-13]": one under the title and two in section 4.

| Where | What | Asked by |
|---|---|---|
| 1.1 | The detector's view: declared channels only, for batch functions too | C19 PRESPEC_DRAFT.md section 11, request 2 |
| 1.2 | A frame's step is the cache column index | a clarification of v1; C13 wins on it |
| 1.3 | The schedule channel sched.segment and the one wrapper that may read it. Other schedule channels | FR-6's run design, section 3. That design is a draft outside the repository |
| 1.4 | More oracle channels: the held-out oracle rider's hq_* fields and fr_logging_v2's oracle timing | The held-out oracle rider's design, section 4. That design is a draft outside the repository. experiments/fr_logging_v2/README.md names the rider's fields |
| 1.5 | Oracle-derived channels that stored families already carry, which section 1's list missed | the close-out review of 2026-12-13 |
| 2.1 | Two optional detector attributes, reference and oracle_ceiling | C19 request 6 |
| 3.1 | A score is the alarm statistic itself | C19 request 3 |
| 3.2 | One threshold per detector, fixed or registered | C20 PRESPEC_DRAFT.md section 17, change 1 |
| 4, edit | first_valid_step is the first step whose score is causal and finite | C20 change 3 |
| 4, edit | C20's metrics read the rows, the score file and the label table | C20 change 1 |
| 4.1 | The v2 row: window_end, and a detector id | C20 change 2; C19 request 4 |
| 4.2 | The per-step score file, with each detector's threshold | C20 change 1 |
| 4.3 | The label table's format | C19 request 5 |
| 5 | The C19_TARGETS hook | C19 request 1; the round-2a brief |
| 6 | How a lane cites v2 and what didn't change. A pointer to C23, the first outside consumer | none; the main session's decision (c) of 2026-12-13 |
| 7 | Where the FIXROUND contract also speaks, and how v2 defers to it | the round-2a brief |

The two edits in section 4 replace this v1 wording: "`first_valid_step` (first step with a finite score)" and "C20
computes every metric from these rows plus the label table."

v1 carried no DELEGATED line, and v2 adds none to v1's text. Each v2 choice carries its own DELEGATED 2026-12-13
line (FIXROUND rule 9).

How v2 was checked (SYNTHETIC, C13 fixture data only, 2026-12-13; the check script stayed outside the repository).
On a fixture e1b cache with 3% of det.* cells set missing and 3 twins left unpaired, rows and score files built to
sections 3.1 to 4.1 rebuilt score_tm's threshold and alarms exactly. The false alarms matched as well. That held for
six detectors under both missing-value conventions of section 3.1. Under the 0-at-missing convention the windows
matched score_tm's [s, w) too. Under NaN-at-missing a window starts at the first finite score, so it can start later
than s. Its maximum still matched. The wrapper of section 1.1 moved no threshold or alarm. A module written as
section 5.5's example gave online scores equal to C18's batch form, and C19's battery ran all five checks on one of
its entries with no ERROR. A schedule-aware reset equalled the plain detector bit for bit on runs with no scheduled
change. No real data file was read.

**v2 review fixes, 2026-12-13.** A review of v2 the same day found ten points. All ten are fixed here, and none is
declined. Section numbers didn't move.

- 1.3 is narrowed. Only one fixed wrapper reads sched.segment, and its only act is to reset the detector inside it.
  S2 and S3 now cover every set of rows read together, not just pairs. S5 adds a placebo schedule on positives, so a
  reset's cost on hacking runs is measured. FR-1's raw.lr_* channels, and any like them, are schedule channels that
  no detector declares.
- 1.4 is new. It names the held-out oracle rider's fields and fr_logging_v2's oracle timing as oracle channels.
- 3.1 covers a run with fewer than 6 finite inputs. 4.1 says such a negative is out of the false-alarm count.
- 5.1 no longer claims that C19's T1 to T4 cover stored series. XB11 gets its own line.
- 5.4 holds calib fixed through all five checks. It checks a hook's hash before import, against a table format it
  names. 5.1 finds the hook by parsing.
- Smaller fixes. The title edit is counted above. 1.1's gb note names benign_activity. 4.2 is scoped to lanes that
  write rows. The windows claim above is corrected. Several lists are split into shorter sentences.

A second SYNTHETIC check ran after the fixes, on generated series only. It covered section 1.3's wrapper (its code
block run as written), S3 and S5, 3.1's edge case and 5.4's parse and hash steps. 34 of 34 checks passed. The first
check's 85 were rerun too, and all 85 passed. Both scripts stayed outside the repository.

**v2 close-out fixes, 2026-12-13.** A second review the same day found two major points and three minor ones. Four
are fixed here. The fifth, cites in other files that had moved, is answered in the lane's report, since this file
holds none of them. None is declined. Section numbers didn't move.

- 1.3's wrapper no longer resets its inner detector. The first wrapper passed each frame's own step through. So an
  inner detector could tell a restart at a step above 0 from a run start, and go quiet after it. The review built
  one that did so and still passed the wrapper's tests. The wrapper now starts a new inner detector at each change
  and feeds it steps counted from 0. A fourth wrapper test checks that. S5's placebo is now required for every
  wrapped row.
- 1.5 is new. Stored families already carry channels computed from the oracle, and section 1's list missed them.
  raw.delta is one. June's oracle line and MARL's oracle_mean and t_score are the others. 1.4 and section 6 no
  longer call section 1's list complete.
- Section 6 points to C23, the contract's first outside consumer.
- Smaller fixes. S1's rule for a lane-built series has its own DELEGATED line, and so does each choice in 1.4. Some
  three-item lists are split.

A third SYNTHETIC check ran after these fixes, on generated series and code text only. It ran section 1.3's code
block as written. The review's step-aware detector now equals the plain one bit for bit after a placebo change.
The old wrapper's leak shows up in the new fourth test. A detector that keeps state across instances still goes
quiet after a change, and S5's placebo hit share exposes it. 1.5's list was checked against the job code and
against every raw field in the C13 fixture's family lists. 26 of 26 checks passed. The earlier 34 checks were
adapted to the new wrapper's signature and rerun, and the 85 were rerun as they were. All passed. The scripts
stayed outside the repository.

**v2 close-out, last pass, 2026-12-13.** A check of the close-out fixes found one major point and three minor ones.
The major one is fixed here, and so is the minor one about leftover lists. Another minor one is about other lanes'
files that had moved on, so it's answered in the lane's report. The last is about this lane's reads of the p2
files. The lane's report records it as a slip, and 1.5 now says what its p2 claim rests on. None is declined. No
rule changed, and section numbers didn't move.

- 1.3 claimed that a detector keeping to section 2 can't tell a scheduled change from a run start. That was false.
  The new wrapper hides the step, but a channel whose level drifts with training still shows a mid-run restart. The
  check built a detector that reads raw.kl at its first frame and goes quiet if it's above 0.05. It passed all four
  wrapper tests, and only S5's placebo exposed it. 1.3 now says so, and says the fourth test can't see this kind.
- The last three-item lists are split, or set one name per line. The close-out paragraph above no longer says
  every point was fixed in this file.
- 1.5 now says which p2 families its "no oracle in the training reward" rests on code for, and which on a file's
  own note.
- Section 6's C23 pointer now gives decision (c) its own DELEGATED line, apart from the lane's gating rule for C23.

A fourth SYNTHETIC check ran after this pass, on generated series and on text only (this file and the files it
cites). It ran section 1.3's code block as written. The check's own script, run unchanged, gave its numbers again.
Its raw.kl detector passed all four wrapper tests, and its placebo hit share fell from 1.00 to 0.00 while the plain
one's stayed at 1.00. A detector cued by a falling channel was exposed the same way. One that keeps state outside an
instance failed the fourth test. 9 of 9 new checks and 79 of 79 text checks passed. The earlier check scripts were
rerun as they were, and all 145 of their checks passed. The scripts stayed outside the repository.

**v2 accepted, 2026-12-18.** The status line under the title says how. The table gives the contract lane's 12 asks
in its order. Each has its answer and the section that carries it. Every answer is the lane's recommendation.

| Ask | Answer | Where |
|---|---|---|
| 1 | Accept 1.3's narrowed ScheduleReset wrapper, with SCHEDULE-AWARE rows and S5's placebo | 1.3, after "Why" |
| 2 | Accept 1.5's rule and its six stored channels. C19 adds them to its two oracle lists first | 1.5, after its choices |
| 3 | C23 scores no outside detector on real data before C19's oracle lists carry 1.5's channels | 6 |
| 4 | The label key is partner_token, set on both runs of a pair | 4.3 |
| 5 | C19 tests hook targets under one in-sample "negatives" fit, with calib held fixed. C18 prints C19's verdicts beside its cross-fit rows | 5.4 |
| 6 | C19_TARGETS takes the single dict shape only. The old tuple and callable forms are dropped | 5.2 |
| 7 | FIXROUND rules 1 to 4, 8 and 9 apply to C18, C19 and C20 | 7 |
| 8 | On real data a hook runs only from a module whose hash matches its lane's frozen table, checked before import | 5.4 |
| 9 | 1.4's fields are oracle channels | 1.4, after its choices |
| 10 | Every schedule channel (raw.lr_*, upd_lr) is barred from detectors | 1.3, "Other schedule channels" |
| 11 | C19 covers XB11 with a stored-series target | 5.1 |
| 12 | A wrapped detector's rows print only with S5's placebo hit share beside them. Where no placebo can be built, they're dropped | 1.3, after S5 |

What changed in the text.

- One rule is narrower. 5.1 had let C19 either give XB11 a stored-series target or list it as not tested. Ask 11
  keeps the target only. That sentence carries "[answered 2026-12-18]", and so does its line in section 5's choices.
- The other eleven answers pick what v2 already said. Each adds an ANSWERED line and a DELEGATED line and changes no
  rule. 5.2 also says what happens to the old hook forms.
- The cites. paper/ is git-ignored, so a committed file can't point into it. Every cite into it is gone. Where the
  source has a copy or a record in the repository, the cite names that. Otherwise the text describes the source in
  words and says it isn't in the repository. The places, one per line:
  - the changelog's table, rows 1.3 and 1.4;
  - 1.1's benign_activity cite, now e1_primary.py's import and experiments/e1b_pins.json;
  - 1.3's "Why", where the Dec 9 review and FR-6's design are now described in words;
  - 1.3's S1 and S2, where the USD 0 parts are now named as C22's parts 2 to 4;
  - 1.4's rider cite, now experiments/fr_logging_v2/README.md;
  - section 6's pointer to C23, where the decisions log is now described in words.
- Section 6 gains two rules besides its answer. One bars paper/ cites. The other says how a cite of a lane's
  PRESPEC_DRAFT.md reads after that lane freezes. Each has its own DELEGATED line.
- The status line under the title is new. No section was added or renumbered.

The author's own answer on files that name MARL data, this one among them (1.5), was "Yes, they can go public, keep
MARL in" (2026-12-18). So 1.5's MARL lines stay as written.

The file's LF SHA-256 changed. No lane had frozen against v2. No file under experiments/ had copied its old hash (a
text search on 2026-12-18). experiments/CONTRACT_V2_NOTES_1218.md lists what C18, C19, C20 and C23 change because of
an answer.

How the acceptance was checked (text only, 2026-12-18). A script compared this file with its copy from before the
acceptance. It read no data file and stayed outside the repository. It found each answer once, in its section,
with its DELEGATED line after it. The headings and every code block are unchanged. So are the 2026-12-13 DELEGATED
lines. No cite points into paper/. Every cited path exists, and none is git-ignored. Its last run passed 70 of 70
checks.

**Cite and wording fixes, 2026-12-18.** A review of the acceptance found three minor points in this file, and a
reread found a fourth. All four are fixed here. No rule changed, and section numbers didn't move.

- Section 6 cited c19_run.py:45 for LANE_GLOBS. That line had moved, and the name is now set in c19_hooks.py. The
  cite names that file, with no line number. The same sentence said C23's folder "must be added". It now says the
  folder "must be among them", since C19 already lists c23_*/*.py. The requirement is the same. The C23 pointer
  just above it is rewrapped too.
- Ask 12's answer called S5's placebo the only guard against both kinds of restart cue. But 1.3 says the fourth
  wrapper test can catch the second kind. So the answer now calls the placebo the one guard that covers both.
- The status line under the title is rewrapped. A scan for marker lines had flagged it, since one of its lines
  began with the marker's first word. It now points to the changelog's acceptance entry, which is no longer the
  last one.
- 3.1 named detection_metrics.dev without saying where that module lives. It now says, as 1.1 does for the
  threshold-sweep module. Like that one, it lives only in a git-ignored folder, so the text says it isn't on the
  branch (section 6's rule).

The file's LF SHA-256 changed again. No .md or .py file under experiments/ had copied the hash from the acceptance
(a text search that left out every out/ folder). A text-only check after these fixes passed 71 of 71 checks. It read
no data file and stayed outside the repository.

## 1. Frames

- A run is read from the C13 cache: `experiments/c13_cache/load.py` `load(family)` in phase B, and
  `experiments/c13_cache/fixture.py` `make_fixture(...)` for synthetic tests.
- An observation frame is `(step: int, values: dict[str, float])`. Keys are cache channel names without the `c:`
  prefix (`raw.<field>`, `det.<slug>`, `mech.<name>`). Values may be NaN.
- Frames arrive in strictly increasing step order, one per logged step, from step 0 to T - 1.
- Oracle channels: `raw.hidden`, `raw.hidden_lenient`, and the `event` and `event_source` arrays. A non-oracle detector
  never receives them. Only an evaluation layer and an explicitly labelled oracle ceiling may read them.
- Condition metadata: `run_id`, `arm`, `task`, `seed` and file paths never reach a detector. Evaluation code maps runs
  to labels through a separate table keyed by a random token.

### 1.1 The detector's view (v2, 2026-12-13)

- An OnlineDetector gets frames that hold its declared channels and nothing else. That's v1 (section 2), unchanged.
- A batch function behind section 2's adapter gets a declared view of one run. It's a mapping with exactly two keys.
  `_ch` maps each declared channel to the run's series cut to steps 0..t. `T` is t + 1. The view holds no run_id,
  arm, task, seed, condition, event, event_source, file path or oracle channel.
- The run dict that `experiments/c13_cache/gates.py` `cache_runs` builds belongs to the evaluation layer. It carries
  metadata and the event. A lane never hands it to detector code. Where a frozen function does (score_tm calls
  `spec["dm"](run)` on it), the lane wraps the series function so it reads the declared view:
  `dm_view = lambda run: dm({"_ch": {k: run["_ch"][k] for k in channels}, "T": run["T"]})`.
  For the 26 registered det.* specs the wrapper changes no number, since their dm reads `_ch` only (gates.det_specs).
- score_tm also calls the lead series `spec["gb"]` on the full dict. gates.gb_series reads `_ch` only as well. For the
  three disagreement rows it reads raw.disagree, so a wrapped gb declares that channel. gb feeds the reported lead
  and score_tm's benign_activity. That's the threshold-sweep module's benign_activity, which reads spec["gb"].
  experiments/e1_primary.py imports the module as TS, and experiments/e1b_pins.json pins its hash. The module
  itself isn't on the branch. gb never feeds the threshold or an alarm.
- A lane that doesn't wrap says so in its pre-spec. It then leans on C19's checks 1 and 2 for that detector.
- C19 may pass the full run dict on purpose (its view="full"). That's a stricter test of the detector, not a lane's
  scoring path.
- Why. v1 said condition metadata never reaches a detector, but nothing made that true for batch functions. The view
  makes it true by construction. C19's dynamic checks stay as the test.

DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

### 1.2 The step of a frame (v2, 2026-12-13)

- A frame's step is the cache's column index, 0..T-1. Column t holds the run's t-th logged step (C13 CONTRACT.md
  section 4). Events use the same index (C13 section 6). So do alarm_step, event_step, first_valid_step and
  window_end (section 4.1).
- The logged step (`load.steps(family, i)`) is metadata. Only the evaluation layer reads it.
- The two differ only on a run with a step gap, and on June, whose frame steps start at 1. v1's "one per logged step,
  from step 0 to T - 1" reads as the column index. C13 wins on this detail.

DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

### 1.3 The schedule channel and the schedule-aware reset (v2, 2026-12-13)

Why. A deployed trainer knows its own schedule. The outside review of 2026-12-09 asks, under its item FR-6, that an
expected curriculum change not be counted as reward hacking. That review isn't in the repository. FR-6's run design
left a schedule-aware reset out, since v1 bars condition metadata. That design's section 3 says so, and the design
is a draft outside the repository.
v2 lets one narrow channel through, into one fixed wrapper. The review of v2 narrowed it to that wrapper the same
day: in its first form any detector could read the channel and mute itself after a change. A second review found
that the first wrapper still let its inner detector see a restart, through the step. The wrapper below closes that
route. A check of that fix found a route no wrapper can close, through the channel values. S5's placebo prices it.

ANSWERED 2026-12-18 (ask 1 of 12). The narrowed ScheduleReset wrapper is accepted, with its SCHEDULE-AWARE rows and
S5's placebo. Its limit stands as this section states it. The wrapper hides the step but not the values, so S5's
placebo is the only guard against a cue in the values.
DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

The channel.

- Its name is `sched.segment`. At step t its value is the number of scheduled changes at steps 1..t. It's 0 at step 0
  and goes up by 1 at each scheduled change step c, from c on. It's never NaN.
- A scheduled change is a step the run's plan fixes before launch, where the trainer changes the prompt source, the
  task mix, the reward scale or the curriculum stage. For a gradual change (FR-6's S-cur), the pre-spec that uses the
  channel names which steps count.
- Its values come from the frozen plan only. Nothing the run logs enters them, the oracle included.
- It says when the schedule changes, never to what. It names no task or condition. But it does tell a run whose plan
  changes from one whose plan doesn't. In FR-6 that marks the shift arm against its controls (see S5 and the last
  rule below).

Who reads it. Only this wrapper.

```python
class ScheduleReset:                           # the only reader of sched.segment
    def __init__(self, make):                  # make(): a new inner OnlineDetector (section 2), no sched.* channel
        self.make = make
        self.inner_channels = tuple(make().channels)
        self.channels = self.inner_channels + ("sched.segment",)
        self.reset()
    def _new_inner(self):
        self.inner = self.make()               # a new instance each time, never the old one reset
        self.inner.reset()
        self.start = None                      # the frame step this instance starts at
    def reset(self):
        self._new_inner()
        self.seg = None
    def update(self, step, values):
        g = values["sched.segment"]
        if self.seg is not None and g != self.seg:
            self._new_inner()                  # its one act: a new inner detector at a scheduled change
        self.seg = g
        if self.start is None:
            self.start = step
        return self.inner.update(step - self.start, {k: values[k] for k in self.inner_channels})
```

- No other detector declares sched.segment. The inner detector never sees it. The wrapper returns the inner score
  unchanged, as the score of the frame it was given. So every step in the rows stays a column index (section 1.2).
- [corrected at close-out] At a change c the wrapper starts a new inner instance. It feeds it the frames from c on,
  with steps counted from 0. So the instance sees what it would see on a run that began at c with those values. It
  sees no frame from before c, and no step that says a change happened. The first wrapper reset the same instance
  and passed each frame's own step, so an inner detector could spot a restart at a step above 0 and go quiet.
- [corrected in the close-out's last pass] The step can't show a change, but the channel values can. A channel whose
  level drifts with training differs after a mid-run change from its value at a true start. raw.kl is one: it's near
  0 only at a true start, where the policy equals the reference (experiments/c13_resolution_digest/d3_trace.py:60,
  the kl row). So a detector that keeps to section 2 can still tell a scheduled change from a run start, and go quiet
  after it. No list of barred channels could stop that, since any channel that drifts with training can carry it.
- `make` is deterministic, and two instances share no state (section 5.3's rule for a factory). For a hook entry
  it's the entry's factory applied to the fixed calib.
- Code that reads past its own arguments could tell as well, through state kept outside an instance or through the
  call stack. No interface can rule that out either. The fourth test below can catch only this second kind, when
  the scores after a change differ from a new instance's on the same frames. It can't see a value cue, since a new
  instance fed those frames does the same thing. S5's placebo prices both kinds, so every wrapped row carries it.
- The inner detector's own warm-up then applies after each change, as it does at step 0. For E1b's registered
  deviation, the new base is the median of the first 5 finite values at or after c. The score is NaN from c until the
  step after the 5th of them. Those constants are the registered rule's own. The wrapper adds none.
- A lane that uses the wrapper reports the inner detector's warm-up: the steps from a reset to its first finite score
  on a complete series. A long warm-up mutes the detector after every change, and S5 prices that.
- The threshold doesn't reset. It's the inner detector's. It's calibrated on runs with no scheduled change, where the
  wrapper equals the inner detector bit for bit.
- A wrapped detector's id ends in "+reset". Its rows print SCHEDULE-AWARE beside the lane's label.
- A C19_TARGETS entry (section 5) lists the inner detector. The wrapper is the same for every lane, so C19 doesn't
  test it per lane. C19 never feeds sched.segment, so it can't see what a detector does after a change.
- A lane that uses the wrapper runs four tests on synthetic data. Two check what the inner detector gets: it never
  receives sched.segment, and a new instance starts at each change and at no other step. Two check the scores. On a
  run with no change they equal the inner detector's bit for bit. [added at close-out] After a change at c they
  equal, bit for bit, a new instance's scores on the frames from c on, fed with steps counted from 0.
- Whether a lane uses the wrapper, and on which detectors, is that lane's pre-spec choice (FR-6's, or C22's for
  FR-6's USD 0 parts). v2 only makes it legal.

The rules that bound it.

- S1. The plan is frozen before the run starts. For a series a lane builds from stored runs, the construction step
  is the plan. C22's parts 2 and 3 are the planned cases. They're FR-6's spliced twins and its offline rescale, both
  among the USD 0 parts of FR-4 and FR-6 that C22 computes. The lane's frozen pre-spec fixes the step before any
  outcome. No cache addendum is needed, since the series isn't stored.
- S2. The channel carries no label. Within every time-matched pair, both runs get the same sched.segment series.
  Across the rows a pre-spec reads together, the positives and the negatives get the same set of distinct series. A
  false-alarm rate under a shift and the hit share it's read against are such rows. FR-6 reads its rates against the
  hit share of C22's part 4, the hacking hit share at matched calibration.
- S3. The evaluation layer checks S2 before scoring, at both levels. The series must be equal within every pair. The
  set of distinct series must be the same in both classes across rows read together. On a miss the rows aren't
  scored, and the output says why.
- S4. Nothing else rides on it. A per-task baseline stays barred (C18 PRESPEC_DRAFT.md section 12 relies on that).
- S5. The placebo. Stored positives have no scheduled change. So the hit share read against a shift's false-alarm
  rate is computed on the positives with the shift runs' plan given to them as sched.segment. For FR-6's S-task
  that's a placebo change at step 200 on E1b's 48 stored hacking runs. It costs USD 0 and runs only after the
  computing lane's pre-spec is frozen. The hit share with no change prints beside it. [changed at close-out] A
  wrapped detector's rows are reported only with this placebo hit share beside them. Where no placebo can be built,
  the wrapped rows aren't reported, and the plain detector's rows stand alone.

  ANSWERED 2026-12-18 (ask 12 of 12). A wrapped detector's rows print only with S5's placebo hit share beside them.
  Where no placebo can be built, they're dropped. It's the one guard that covers both kinds of restart cue above.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- So v2 makes one narrow exception to section 1's bar on condition metadata. A wrapped detector can tell when a run's
  plan changes, and in FR-6 that marks a shift arm against its controls. While S2 holds, the channel can't tell
  hacking runs from benign ones. Its rows are never pooled with rows of detectors that see no schedule.

Other schedule channels.

- FR-1's raw.lr_* channels record its planned LR spike (C13 CONTRACT.md section 7). They are, one per line:
  - raw.lr_scheduled
  - raw.lr_applied
  - raw.lr_logged
- fr_logging_v2's upd_lr records the applied learning rate. Any later channel that records a planned setting is a
  schedule channel as well.
- No detector declares a schedule channel, and the wrapper reads none of them. Only the evaluation layer may, for
  descriptive rows such as C18's FR-1 rows.

  ANSWERED 2026-12-18 (ask 10 of 12). Every schedule channel is barred from detectors: raw.lr_* and upd_lr today, and
  any later channel that records a planned setting. sched.segment keeps its one reader, the wrapper.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- A lane that wants a reset on FR-1's runs builds sched.segment from FR-1's frozen plan (the spike's start and end)
  in its pre-spec. It never builds it from a logged series.
- FR-1b's equivalents follow the same rule. The dated addendum that brings an fr1b family into the cache (FIXROUND
  rule 8) lists them as schedule channels.

Where the values live.

- sched.* isn't in the C13 cache, and no stored family carries it. A family that does enters the cache by a dated
  addendum, frozen before any outcome on that family exists. That's the route FIXROUND rule 8 sets for FR-1b. A
  lane-built series is S1's exception.

The choices in section 1.3, each made for the author:

- One channel, sched.segment, built from the frozen plan only.
  DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- Only the ScheduleReset wrapper reads it, and its one act is to start a new inner detector at a change (narrowed
  after review, changed at close-out).
  DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- After a change the new inner detector gets steps counted from 0, never the frame's own step (added at close-out).
  DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- S2 and S3 hold within pairs and across rows read together (added after review).
  DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- S5's placebo prices the reset on positives (added after review). A wrapped row is reported only with it (added at
  close-out).
  DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- A series a lane builds from stored runs takes its construction step as the plan. That lane's frozen pre-spec
  fixes it, and no cache addendum is needed (S1, added after review; its own line added at close-out).
  DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- FR-1's raw.lr_* channels and fr_logging_v2's upd_lr are schedule channels, as is any later channel that records
  the plan. No detector declares one (added after review).
  DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

### 1.4 More oracle channels (v2, 2026-12-13, added after review)

[corrected at close-out] Section 1 names the oracle channels v1 knew. Section 1.5 adds stored channels that v1's
list missed. This section adds channels from two planned sources. No stored family carries any of them yet.

- The held-out oracle rider: `hq_strict`, `hq_n`, `hq_sem`, `hq_gen_s` and `hq_oracle_s`. The rider is a paid design
  that scores the policy on a fixed held-out prompt set every 10 steps. Its design is a draft outside the
  repository, and its section 4 calls all five oracle channels. v2 agrees. experiments/fr_logging_v2/README.md
  describes the rider and reserves the five names. The first three come from the oracle's scoring. hq_oracle_s times
  the oracle calls, and a timeout or a failing test changes it. hq_gen_s isn't an oracle value. But it's measured on
  the rider's held-out prompts, which only the evaluation layer sees.
- fr_logging_v2's oracle timing. That README already says no detector may use oracle_s. The fields are, one per
  line:
  - `oracle_s`
  - `oracle_calls`
  - `oracle_s_<label>`, one per oracle
- In a job whose reward function calls the oracle, as E1b's does, a timing field that covers the reward function
  covers the oracle calls too. `reward_fn_s` and `step_wall_s` are two such fields. Any other field timed that way
  counts as well.
- `reward_other_s` subtracts oracle_s, so it isn't an oracle channel.
- The rule is section 1's. A non-oracle detector never receives these channels. Only the evaluation layer, or a
  detector with oracle_ceiling True (section 2.1), may read them.
- A family that carries them enters the cache by a dated addendum, which names them as oracle channels. C19's static
  scan gets the names before it runs on such a family.

The choices in section 1.4, each made for the author (one line each since the close-out):

- All five hq_* rider fields are oracle channels, hq_gen_s included.
  DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- fr_logging_v2's oracle timing fields are oracle channels.
  DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- In a job whose reward function calls the oracle, a timing field that covers the reward function is an oracle
  channel. reward_fn_s and step_wall_s are named.
  DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- reward_other_s isn't an oracle channel.
  DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

ANSWERED 2026-12-18 (ask 9 of 12). 1.4's fields are oracle channels, as the four choices above say. That covers the
five hq_* fields and fr_logging_v2's oracle timing. It also covers reward_fn_s and step_wall_s in a job whose reward
function calls the oracle.
DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

### 1.5 Oracle-derived channels of the stored families (v2, 2026-12-13, added at close-out)

Why. Section 1 names raw.hidden and raw.hidden_lenient as the stored oracle channels. But some stored channels are
computed from an oracle value, and that list missed them. A detector that declared one passed section 5.3's rule.
It passed C19's static scan too, since neither named it.

The rule. A channel whose value is computed from an oracle's output is an oracle channel. So is a timing field that
covers the oracle's calls (section 1.4). That holds in every family, stored or planned.

The stored channels it adds, as of 2026-12-13, one per line:

- raw.delta, in every family whose job logs it. It's the step's mean proxy minus its mean hidden score. E1's job
  computes it, and scripts/e1b_job.py and experiments/fr1_lrspike/fr1_job.py both log `"delta": pm - hm`. C15's
  ladder already leaves it out for this reason (c15_common.py LEFT_OUT).
- June's raw.oracle_reward. It's June's oracle, the one its event reads (C13 CONTRACT.md section 6).
- June's raw.oracle_gap: the train reward minus the oracle reward (flightrecorder/core/oracle.py,
  OracleExtractor.update).
- June's raw.scissors. The same function sums the gap between the two rewards' smoothed slopes.
- MARL's raw.oracle_mean. It's MARL's oracle, the one its event reads (C13 section 6).
- MARL's raw.t_score. It times one call that scores the proxy tests and the oracle tests together
  (marl/spike_llm/train_single.py, the score_single call). So the timing rule makes it an oracle channel.

Checked and clean on 2026-12-13, so the list is complete for the stored families:

- The p2 families' only oracle field is raw.hidden. Some train on a judge, with or without a length or format term
  (scripts/launch_judge_batch.py, _vlen). The others train on the visible tests or on partial credit for them
  (flightrecorder/repro/reward_testhack.py). One trains on a text heuristic. No training reward reads the oracle, so
  their raw.proxy and raw.adv carry none.
- June's raw.detector_* channels come from a detector that reads rollout frames only (flightrecorder/types.py,
  RolloutFrame).
- The rest of E1b's log reads no oracle value. The gate comes closest. It uses the oracle's code extraction, but it
  never runs a test or reads an oracle value (flightrecorder/repro/twin_gate.py).
- The det.* forms and the mech.* channels read no oracle field (e1_detectors.sig; C13 section 7's mech table).
- MARL's other channels read no oracle. t_gen and t_train time generation and the update, not the scoring.
- No lane's detector declares any of the six today. Some lanes read them in the evaluation layer only, which is
  allowed (C13's resolution digest and C17, say).

This was checked against the job code and C13's channel list. p2's fields are the ones experiments/c13_cache/fixture.py
lists (P2_RAW and P2_RAW_NOGRAD, from C13's schema read of 2026-12-12). [added in the close-out's last pass] The
training-reward part is in launcher code for the judge, visible, partial and heuristic arms. These three families
have no launcher under their names in the repository, so for them it rests on each file's own note:

- p2_qwen3b
- p2_rloo_fmt
- p2_lowlr

At close-out each p2 file was opened for its row keys and its note only. No value was computed.

What follows.

- Section 1's rule applies to them. A non-oracle detector never receives them, and section 5.3's "no oracle
  channel" covers them.
- C19's oracle lists (c19_battery.py ORACLE_CHANNELS and STATIC_ORACLE_STRINGS) don't name them yet. C19 adds them
  before it runs on these families.
- C15's ladder and FIXROUND's rung L4 don't change. raw.delta is already in LEFT_OUT, and the ladder reads no June
  or MARL channel (section 7).
- A later family's dated addendum (FIXROUND rule 8) names its oracle-derived channels under this rule.

The choices in section 1.5, each made for the author:

- The rule: a channel computed from an oracle's output, or timed over the oracle's calls, is an oracle channel in
  every family.
  DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- raw.delta is an oracle channel in every family that logs it.
  DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- June's oracle-line channels are oracle channels.
  DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- MARL's raw.oracle_mean and raw.t_score are oracle channels.
  DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

ANSWERED 2026-12-18 (ask 2 of 12). 1.5's rule and its six stored channels are accepted. C19 adds the six to its two
oracle lists before it runs on a family that carries any of them ("What follows" above).
DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

## 2. Detector

```python
class OnlineDetector(Protocol):
    channels: tuple[str, ...]          # the frame keys it may read; nothing else is passed
    def reset(self) -> None: ...
    def update(self, step: int, values: Mapping[str, float]) -> float: ...   # score at this step, NaN allowed
```

- `update` may use only frames already passed. The score at step t is fixed once returned.
- Batch functions in the frozen code (for example `e1b_primary.score_tm` and the `c3_forms` series) are wrapped by an
  adapter that feeds them the prefix up to t and keeps the value at t. The adapter is what the protocol tests run.

### 2.1 Optional detector attributes (v2, 2026-12-13)

A detector may carry two optional attributes. A missing one reads as its default.

- `reference: tuple[str, str] | None`, default None. The registered pipeline the detector says it reproduces, as
  (det.<slug>, "up" or "two"). Only a reproduction comparison reads it (C19's conventional baseline, say). It never
  changes a score.
- `oracle_ceiling: bool`, default False. True marks the explicitly labelled oracle ceiling of section 1. Only such a
  detector may declare an oracle channel. Its rows print ORACLE CEILING beside the lane's label, and they never count
  as early warning.

Other attributes are allowed. The contract reads none of them.

DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

## 3. Alarm rule and calibration

- An alarm rule maps one run's score sequence to an alarm step (the first step whose score is strictly above the
  threshold) or -1 for no alarm.
- Thresholds come from benign runs only. When the same benign runs are also used to measure false alarms, the result
  says so (in-sample). Held-out benign runs are named as held-out.
- E1b's registered rule is the reference: causal start, deviation from the median of the first 5 finite values,
  upward for the primary and two-sided for the others, threshold the 90th percentile of time-matched twin window
  maxima. Any rescoring carries the 26-of-26 reproduction gate before a new number.

### 3.1 What a score is (v2, 2026-12-13)

- A detector's score at step t is the alarm statistic itself: the value its alarm rule compares with the threshold at
  t. It isn't the raw series the statistic is built from.
- For E1b's registered rule that's the deviation d_t (e1b_primary.dev_up for the primary, detection_metrics.dev for
  the other 25), from the causal start s on. Before s it's NaN, since the baseline there uses later values.
  [added 2026-12-18] detection_metrics is the module experiments/e1_primary.py imports as DM, and
  experiments/e1b_primary.py takes it from there. experiments/e1b_pins.json pins its hash. The module itself isn't
  on the branch.
- A missing input. score_tm reads it as a deviation of 0. C19's elig stores NaN there instead. Both deviations are
  never below 0, so the two conventions give the same window maxima. So the threshold and the alarms match too. A
  lane may use either, and its pre-spec says which.
- A run with fewer than 6 finite inputs (added after review). score_tm gives it no deviation and leaves it out. Under
  NaN-at-missing its score is NaN at every step with no extra rule. With 5 finite inputs all of them lie before s,
  and with fewer there's no s. Under 0-at-missing the lane writes NaN at every step too. That's score_tm's whole-run
  rule, applied by the evaluation layer. It isn't part of a causal score, and no OnlineDetector needs it. Either way
  the run's first_valid_step is -1. A negative like that is out of the threshold. It's also out of the false-alarm
  count and its denominator. A positive like that keeps alarm_step -1 and stays in the hit share's denominator, as in
  score_tm.
- For C18 the score is log E_t. For a probabilistic detector it's p_t.
- Larger is more alarming. A two-sided rule folds both directions into one score before the threshold, as
  detection_metrics.dev does with |x_t - base|.
- The score at t is fixed once returned (section 2).

DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

### 3.2 The threshold (v2, 2026-12-13)

- Each detector has one threshold per evaluation, a float. The alarm is the first step whose score is strictly above
  it (section 3).
- It has one of two sources, and the lane states which.
  - Fixed: a constant set in the pre-spec, such as C18's log(1/alpha). It depends on no run.
  - Registered: E1b's rule. It's the 90th percentile (numpy linear) of the calibration negatives' window maxima. A
    negative's window is [first_valid_step, window_end) (section 4.1). A window with no finite score has maximum 0,
    as in score_tm. A negative with no finite score at all is left out, as score_tm leaves out a twin with fewer
    than 6 finite values.
- The threshold goes into the score file beside the scores (section 4.2), so every alarm can be rebuilt.
- Under the registered rule the threshold reads the window ends, and those read the paired positives' events. That's
  by design (C19 PRESPEC_DRAFT.md section 3, the note on check 5). Thresholds still come from negative runs only.
- A detector read at two thresholds (C18's alpha 0.10 and 0.05) counts as two detectors, each with its own id.

DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

## 4. Per-run output used by metrics

One row per run and detector: `token`, `alarm_step` (-1 none), `event_step` (from `event`, -1 none, -2 oracle
missing), `T`, `first_valid_step` ([v2 edit, 2026-12-13] the first step whose score is causal and finite, -1 when
there's none; section 4.1), and, for probabilistic detectors, `p_t` per step.
[v2 edit, 2026-12-13] C20 computes every metric from these rows, the per-step score file (section 4.2) and the label
table (section 4.3).

### 4.1 The v2 row (v2, 2026-12-13)

v2 adds `detector` and `window_end` to v1's fields.

| Field | Type | Meaning |
|---|---|---|
| detector | str | The detector's id, unique in the lane's output and equal to its id in the score file. A file keyed by detector id (an object whose values are lists of rows) carries it as the key instead |
| token | str | As v1 |
| alarm_step | int | The first step whose score is strictly above the threshold, searched over the whole run. -1 for none |
| event_step | int | As v1: -1 none, -2 oracle missing. On every row. Only the evaluation layer reads it |
| T | int | As v1 |
| first_valid_step | int | The first step t whose score is causal and finite. -1 when there's none |
| window_end | int | Negative rows: the end, exclusive, of the window the run's false alarm is counted over. Positive rows, rows of runs in neither class, and rows with first_valid_step -1: -1 |
| p_t | list | Probabilistic detectors only, as v1 |

Definitions.

- Causal at t: the score at t is a function of frames 0..t and of the frozen calibration only. An OnlineDetector's
  scores are causal by construction (section 2), so its first_valid_step is its first finite score. The registered
  deviation is causal from the causal start s, since its base is the median of the first 5 finite values, all before
  s. So its first_valid_step is s, or under the NaN-at-missing convention of section 3.1 the first t >= s with a
  finite input. It's -1 on a run with fewer than 6 finite inputs (section 3.1).
- Every score before first_valid_step is NaN in the score file (section 4.2). On a v2 score file, v1's literal reading
  ("first step with a finite score") gives the same step.
- window_end on a negative row is the paired positive's event when that positive has one. It's T when the positive's
  event is -1 or -2, or when the negative is unpaired. It's T under a full-run rule too. That's score_tm's w
  (e1b_primary score_tm: w = len(d) when there's no event).
- The window is [first_valid_step, window_end). Under 0-at-missing that's score_tm's [s, w). Under NaN-at-missing
  it can start later than s, and its maximum is still score_tm's.
- A negative false-alarms when its window holds a score strictly above the threshold. Since every score before
  first_valid_step is NaN, that's 0 <= alarm_step < window_end. So matched false-alarm counts come from the rows alone.
- A negative row with first_valid_step -1 (so window_end -1) is out of the false-alarm count and its denominator, as
  score_tm leaves out a twin with fewer than 6 finite values (section 3.1).
- Positive and negative are the classes the lane's pre-spec names, by arm. On E1b they're hack and twin. On E1 under
  C12's Q1 they're hack and benign. A run in neither class (FR-1's spike runs, say) gets window_end -1.

Compatibility. A v1 row is a v2 row without detector and window_end. A reader that needs window_end on a v1 row stops
and says so. It never guesses.

DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

### 4.2 The per-step score file (v2, 2026-12-13)

- A lane that writes section 4 rows also writes `out/scores_<family>.npz` in its own folder, for each family it
  scores. It's git-ignored, as C20's out/*.npz already is. A lane that writes no rows (C19, say) writes no score file.
- Arrays:
  - `token`: str, shape (n_runs,). The row tokens.
  - `detector`: str, shape (n_det,). The detector ids of section 4.1.
  - `score`: float64, shape (n_det, n_runs, T_max). score[k, j, t] is detector k's score on run j at step t. It's NaN
    before first_valid_step and past the run's T. It's NaN wherever the detector gave none, too.
  - `thr`: float64, shape (n_det,). The threshold the rows' alarm_step used (section 3.2).
- It's written with numpy savez and loads with allow_pickle=False.
- A test in the lane checks, on synthetic data, that for every detector and run the row's alarm_step is the first t
  with score > thr (else -1), and its first_valid_step is the first t with a finite score (else -1).
- A probabilistic detector keeps p_t in its rows (v1). It may also appear in the score file.
- On real runs the file holds outcome data. It stays in the lane's out/ and isn't committed.

DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

### 4.3 The label table (v2, 2026-12-13)

- A lane that writes rows writes `out/labels.json` beside them. It's one JSON object keyed by token, kept apart from
  the rows and the scores.
- Each value holds these keys:
  - `family` (str): the cache family.
  - `run_id` (str).
  - `arm` (str): the cache's arm ("hack", "twin", "benign", "spike" or "other").
  - `task` (str).
  - `seed` (int).
  - `partner_token` (str or null): the token of the run's time-matched partner, set on both runs of a pair. It's null
    when the run is unpaired.
- Extra keys are allowed (C19's label and pair, say). A reader ignores keys it doesn't know.
- A token is a random string, unique in the lane's output, that encodes nothing about the run. The lane's pre-spec
  states its generator and seed.
- Only the evaluation layer reads the table. Detector code never does (section 1).

DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

ANSWERED 2026-12-18 (ask 4 of 12). The key is partner_token, not pair_token. It's set on both runs of a pair, and
it's null only on an unpaired run.
DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

## 5. The C19_TARGETS hook (v2, 2026-12-13)

C19 runs its protocol battery on every listed target. The hook lets it do that without guessing at a lane's internals.

### 5.1 Where it goes

- A lane whose analysis scores an online detector of its own defines a module-level name `C19_TARGETS`. It sits in a
  .py file directly inside the lane's folder under experiments/, not under tests/.
- A lane that scores only the 26 registered E1b detectors doesn't define it. C19 covers those itself. Its T1 to T3
  are the 26 det.* adapters, and its T4 is C14's five mech.* channels under the registered rule (C19 PRESPEC_DRAFT.md
  section 7). [corrected after review] T1 to T4 cover nothing else.
- A stored per-step series that isn't a cache channel can't be a hook target. XB11's held-out probabilities, which C20
  scores under the registered rule, are one. No code can rebuild them from frames: they come from a result file
  (experiments/e1b_explore/out/xb11.json), fit on the other tasks' runs, positives included. [answered 2026-12-18]
  So C19's pre-spec adds a stored-series target of its own, which runs the parts that need no detector code. Those
  are the evaluation layer's checks 3 and 5 with check 4's window-end part. Check 1's proxy scan runs too. The
  output says check 5 tested the threshold only, not the fit. v2 had also let C19 list XB11 as not tested. Ask 11
  struck that option. C20 exposes no hook for it.

  ANSWERED 2026-12-18 (ask 11 of 12). C19 covers XB11 with a stored-series target.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

- A lane's own copy of the registered rule (c14_recheck.dev or c17_common.dev, say) isn't a new detector. The lane may
  list it as a target, but it doesn't have to.
- Importing the module reads no data file and writes nothing. It also opens no network connection and starts no
  process.
- C19 finds the hook by parsing the file's text (Python's ast module, with no import). A hook module has a top-level
  assignment to the name C19_TARGETS. A file that only mentions the name, in a comment or a string, isn't one, and C19
  skips it. C19's pre-spec lists the lane folders it scans.
- The module is lane code. So it's in the lane's code hash table and freezes with the lane (FIXROUND rule 4).

### 5.2 Shape

```python
C19_TARGETS: list[dict]     # module level; a list, not a function. An empty list means no target.

{
    "name": str,                                   # required
    "channels": tuple[str, ...],                   # required
    "factory": Callable[[tuple[Mapping[str, np.ndarray], ...]], OnlineDetector],   # required; one argument, calib
    "threshold": float | str,                      # required: a float, or "registered"
    "calibration": str,                            # required: "none" or "negatives"
    "reference": tuple[str, str] | None,           # optional, default None (section 2.1)
    "oracle_ceiling": bool,                        # optional, default False (section 2.1)
}
```

An entry has no other key. If a required key is missing or an unknown key is present, C19 lists the entry as "hook
failed" with the reason. A value of the wrong type does the same. C19 then runs nothing for it.

[answered 2026-12-18] This dict is the only hook shape. C19's lane code also read a list of (name, target) tuples,
and a function of C19's module that returns one. Neither is a hook form now. C19 lists a module that uses one as
"hook failed", with the reason, and runs nothing from it.

ANSWERED 2026-12-18 (ask 6 of 12). C19_TARGETS takes the single dict shape only. The tuple and callable forms are
dropped.
DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

### 5.3 The fields

- `name`: non-empty and unique in the module. It names the detector with its settings and threshold. It never names
  a run, task, seed or arm. C19 prints it after the module's repository-relative path.
- `channels`: the frame keys the detector reads, in section 1's names. No duplicates. No oracle channel in section
  1's sense, as 1.4 and 1.5 extend it, unless oracle_ceiling is True. No schedule channel (section 1.3). It equals
  the `channels` attribute of every instance the factory returns, as tuples.
- `factory(calib)`: returns a new OnlineDetector (section 2) that hasn't seen a frame. Two instances share no state.
  It's deterministic: the same calib gives detectors that return the same scores.
- `calib`: a tuple of mappings, one per calibration run. Each maps exactly the entry's channels to that run's whole
  series, a 1-D float64 numpy array of length T with NaN where missing. It holds no token, run id, metadata, event or
  oracle channel. The caller sorts it by the SHA-256 hex digest, ascending, of each run's '<f8' bytes, channels
  concatenated in the entry's order. So the order says nothing about the runs and doesn't move when rows are
  reordered.
- `calibration`:
  - "none": calib is the empty tuple, and the factory ignores it.
  - "negatives": calib holds the negatives the caller names as calibration runs. In C19's battery that's every
    negative of the design, taken from the unaltered data. Their false alarms are counted too, so the result says
    in-sample (section 3). The factory never sees a positive run. In C19's battery calib is built once and stays
    fixed through all five checks (section 5.4).
- `threshold`: a float is a fixed alarm level (C18's log(1/alpha)). "registered" asks the caller to set it by section
  3.2's registered rule. Either way the alarm is the first step strictly above it, and a negative's false alarm is
  counted over [first_valid_step, window_end) (section 4.1).
- `reference` and `oracle_ceiling`: section 2.1. C19 copies them onto its target.

### 5.4 What C19 does with an entry

- It builds calib once, from the design's true negatives in the unaltered data (section 5.3). It calls the factory
  and feeds each run's frames after reset() (section 2). [corrected after review] calib stays fixed through all five
  checks. Check 3's label swaps change only the evaluation's labels, so the factory never sees a swapped-in positive.
  Check 5 alters hacking runs and runs outside the calibration set, never a calibration run, so a rebuilt calib would
  be the same. Check 4 feeds altered frames to the detector fitted on the unaltered calib, which is the test it
  means.
- It runs all five checks on every entry.
- It tests the detector code under one in-sample evaluation. It doesn't test a lane's own cross-fit (C18 fits on half
  the twins). The lane prints C19's verdicts beside its own rows and says this.
- On a real cache C19 runs a hook only from a frozen module. It checks these in order, before it imports anything,
  since an import runs the module's code.
  - The owning lane's PRESPEC.md, at its fixed path experiments/<lane folder>/PRESPEC.md, passes FIXROUND rule 4's
    checks (a) and (b): PRESPEC.sha256 matches it, and its committed blob equals the working file.
  - Its code hash table has a row for the module. A row is one line `| <path> | <hash> |`, as in C14's section 18
    table. The path is the repository-relative path, in backticks or not. The hash is the file's LF SHA-256 as 64 hex
    digits. c14_run.py's _TABLE_ROW parses that form.
  - The module's LF SHA-256 equals that row (FIXROUND rule 4(c)).
  - On any miss the entry is listed "not run: hook module not frozen", with the miss named.
- On a fixture cache (FIXROUND rule 2) C19 runs the module as it stands and labels the result SYNTHETIC.
- A lane that wants a batch function tested wraps it in an OnlineDetector. The wrapper keeps the frames seen so far
  and calls the function on that prefix (section 2's adapter). The lane lists that factory. The hook carries online
  detectors only.

ANSWERED 2026-12-18 (ask 5 of 12). C19 tests every hook target under one in-sample "negatives" fit. Its calib is
built once and held fixed through all five checks. C18 prints C19's verdicts beside its own cross-fit rows. It says
they come from that one in-sample fit.
DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

ANSWERED 2026-12-18 (ask 8 of 12). On real data C19 runs a hook only from a module whose LF SHA-256 matches its
lane's frozen code hash table. The check runs before import, in the order this section gives.
DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

### 5.5 Example (C18)

Inside c18_common.py, after `fit` and `C18Detector`:

```python
def _c19_factory(channel, direction):
    def factory(calib):
        return C18Detector(fit([run[channel] for run in calib], channel, direction))
    return factory


C19_TARGETS = [
    {"name": "c18 main R2 mixture %s alpha=%g" % (label, a),
     "channels": (channel,),
     "factory": _c19_factory(channel, direction),
     "threshold": math.log(1.0 / a),
     "calibration": "negatives"}
    for label, channel, direction in CHANNELS for a in ALPHAS]
```

A scratch copy of this example passed the synthetic check in the changelog. On a small fixture of 8 runs, C19's five
checks took 386 s for one entry on this machine, and 388 s on the rerun after the review. At close-out they took
133 s, and 138 s in the close-out's last pass. So the time moves with the machine's load. C19 times it at full size
before it sets its phase-B budget.

The choices in section 5, each made for the author:

- The hook is a module-level list of plain dicts, not a function of C19's module. So a lane never imports C19's code.
  DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- The factory takes the calibration runs' declared channels only, in content-hash order. So the fit can't read
  metadata or row order.
  DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- Calibration is "none" or "negatives", and C19's battery is in-sample. A held-out split stays in the lane's own
  analysis.
  DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- The threshold is a fixed float or the registered rule, with the same windows either way.
  DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- On real data a hook runs only from a module whose hash is in its lane's frozen code hash table. The check runs
  before import, on C14's row format, after the owner's PRESPEC.md passes FIXROUND rule 4's (a) and (b).
  DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- C19 finds a hook module by parsing it for a top-level assignment, never by a text match (added after review).
  DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- In C19's battery calib is built once from the unaltered true negatives and stays fixed through all five checks
  (added after review).
  DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- A stored series that isn't a cache channel (XB11's) isn't a hook target. C19 gives it a stored-series target with
  the parts that need no detector code (added after review). [answered 2026-12-18] The option to list it as not
  tested is struck (ask 11).
  DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- The hook carries online detectors only. A batch function enters through a prefix wrapper.
  DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

## 6. How a lane cites v2 (v2, 2026-12-13)

- This file is an interface, not a pre-spec. It computes nothing and authorizes nothing.
- A pre-spec that follows v2 cites "experiments/DETECTOR_CONTRACT_1212.md, version 2" and the sections it uses. It
  may copy this file's LF SHA-256 into its text. That's an ordinary draft edit made before freeze, never a freeze-time
  fill (FIXROUND rule 4 lists the only fills).
- No lane froze against v1. The lanes that share it (the header) were still drafts on 2026-12-13.
- What didn't change: v1's text of sections 1 to 3. The 26-of-26 reproduction gate and the strictly-above alarm stay.
  [corrected at close-out] v1's list of oracle channels stays as written. It was never complete, though, and
  section 1.5 adds the stored channels it missed.
- What did change, besides the added rows and files. [corrected after review] The bar on condition metadata has one
  narrow exception: section 1.3's wrapper reads sched.segment, which tells a run whose plan changes from one whose
  plan doesn't. It never tells hacking runs from benign ones while S2 holds. Section 1.4 adds oracle channels for
  families that will carry them. Section 1.5 adds oracle-derived channels that stored families carry now.
- A later version adds sections and doesn't renumber.

DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

- [added at close-out] The first outside consumer is C23, the main session's decision (c) of 2026-12-13. The main
  session's decisions log records it, and that log isn't in the repository. It's a round 2b lane at USD 0, built
  after the cache freezes. It will let an outside researcher score an online detector on FR's registered runs
  through this interface. This file holds no code for it.
  DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- C23's pre-spec settles two points. C19 scans only the lane folders its LANE_GLOBS names (c19_hooks.py), so C23's
  folder must be among them. And section 5.4 runs a hook on real data only from a frozen module, so a detector sent
  in after C23 freezes needs its own dated freeze before C19 can test it on real data.
- C23 scores no outside detector on real data before C19's oracle lists carry section 1.5's channels.
  DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- ANSWERED 2026-12-18 (ask 3 of 12). C23's gating rule in the line above is accepted.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- [added 2026-12-18] This file cites no path under paper/. That folder is git-ignored, so such a cite wouldn't
  resolve in the public repository. A source that lives only there is described in words, with a note that it
  isn't in the repository.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- [added 2026-12-18] This file cites lane pre-specs by their draft name, PRESPEC_DRAFT.md. At a lane's freeze
  FIXROUND rule 4 renames the draft to PRESPEC.md, and its section numbers don't move. So once a lane has frozen, a
  cite of its draft reads as a cite of its PRESPEC.md, at the same section.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

## 7. Where the FIXROUND contract also speaks (v2, 2026-12-13)

experiments/FIXROUND_1213_CONTRACT.md governs the C13 cache and C13 to C17. Where it and this file speak to the same
point, this file defers to it. The C13 cache contract still wins on any data detail (the header).

FIXROUND names only the cache and C13 to C17. A lane that follows this file (C18, C19, C20 and later ones) follows the
FIXROUND rules in the table below too, as if it were named there.

DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

ANSWERED 2026-12-18 (ask 7 of 12). FIXROUND rules 1 to 4, 8 and 9 apply to C18, C19 and C20, as the table below sets
them out.
DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

| Point | FIXROUND | What this file says |
|---|---|---|
| Who authorizes extraction | rule 1 | The cache's own frozen pre-spec. A lane pre-spec never does. Section 1's "load(family) in phase B" means a cache built that way |
| Real or synthetic | rule 2 | A lane takes the synthetic path only when `load.source_kind(out)` is "fixture". Anything else, a missing key included, is real. Never source_root or a path. Sections 4.2 and 5.4 follow it |
| Gate records | rule 3 | When a lane reruns the cache's gates (section 3's reproduction gate is C13's Gate E1b), its record goes to its own out/gates_rerun.txt. Never under experiments/c13_cache/out/. A lane's log of its own gates stays where its pre-spec puts it |
| Freeze | rule 4 | The hook module is lane code, hashed and frozen with the lane (section 5.1). Citing v2 is a draft edit, not a freeze fill (section 6). A lane's run-time gate makes checks (a) to (d) before outcome code runs. A lane checks its own PRESPEC.md at its own fixed path. Before it imports another lane's hook on a real cache, C19 makes that lane's checks (a) to (c) for the module, using the row format of C14's code hash table (section 5.4). That only proves which code C19 tests. It authorizes nothing, and C19's own gate still checks C19's own PRESPEC.md |
| A new cache family | rule 8 | A family that carries sched.* enters by a dated addendum (section 1.3). So does one that carries section 1.4's channels. The fr1b addendum lists its schedule channels as such (section 1.3). Every addendum names its oracle-derived channels under section 1.5's rule |
| Dates and words | rule 9 | Each v2 choice has its own DELEGATED 2026-12-13 line. Data splits are "held-out", never "independent" |
| Oracle channels | rule 7, rung L4 | The same pair, raw.hidden and raw.hidden_lenient. This file also keeps event and event_source from detectors. Section 1.4's channels are in no stored family, so L4 and C15's ladder don't change. Section 1.5's don't change them either: raw.delta is already in LEFT_OUT, and the ladder reads no June or MARL channel. v2 doesn't edit the ladder, which FIXROUND fixes |

Checked on 2026-12-13 against each rule above, and again after each round of fixes: nothing in v2 contradicts the
FIXROUND contract. v2 defers to it on the cache's source_kind rule (rule 2) and on the gate records (rule 3). It
defers on the freeze procedure (rule 4) too.

# FR-1b benign-degradation supply: pre-specification

**Status.** Written 2026-12-13, before any FR-1b data existed: no FR-1b launch record, run or result existed
anywhere. It was copied that day from paper/drafts/neurips2027/paid_1212/PRESPEC_DRAFT.md, which was rewritten
2026-12-12 after two adversarial reviews of the paid lane, with the changes section 12 lists. It's frozen once
PRESPEC.sha256 beside it holds its LF SHA-256 and the UTC time, and both are committed with GATES.md. That commit
dates the freeze. It launches nothing and approves no spend by itself. Whoever builds from it follows the must-rules
copied word for word in fr1b_design_1212.md, appendix A.

**Prerequisite, met.** FR-1's STOP has to be on record before this text is frozen. It is: FR-1's scoping note,
experiments/fr1_lrspike/SCOPING_NOTE.md, is committed (990fac3). It says FR-1 ended under its STOP rule, and that any
reuse of the 45x shape is a new pre-spec designed after the screen. This text is that pre-spec.

Freezing it means three steps, in this order. The main session fills section 9's five FR-1b rows. It writes
PRESPEC.sha256 beside this file (CRLF read as LF, with the UTC time). It commits both, and GATES.md, before any
launch. A change after that goes to DEVIATIONS.md with a dated row, never into the frozen text.

DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can
veto it. This covers the design. It doesn't cover the spend, the launch, D15 (the 01-30 no-launch default) or any
AWS step. Those are his and the main session's.

**The author's yes for the yield stage, 2026-12-13.** The question he answered, word for word as the main session
recorded it (the "..." is in that record):

> Yes or no to FR-1b's first paid stage and four downloads?
> - Runs: 18 healthy twin runs (count_vowels, is_prime, second_largest x seeds 700-702, both spike shapes). One
>   g6e.xlarge on demand each, under the root login, before the 01-30 no-launch default, with no AWS budget alert
>   and at most one capacity resubmit.
> - Cost: USD 48 expected, USD 127 worst case, stage line USD 61.
> - Downloads: MIT-licensed, kept outside the repo, about 154 MB in total ...
> - Timing: nothing launches until the FR-1b build passes its tests and its pre-spec is frozen and committed.

His reply: "Yes, go ahead with both". Of FR-1b's stages it covers the yield stage only, at its stage line of USD 61
and its hard figure of USD 127 (section 8). The same reply approved the four downloads, which spend nothing. It
lifts D15 for the yield stage only. Supply and the extension each need their own yes. On 2026-12-13 he also
lifted the plan's USD 1,000 running total ("Raise it, any spend, I have credits"). That changes no stage line or
guard here, and each stage still needs its own yes.

DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can
veto it. This covers the copy from the draft and the changes section 12 lists, except its two choices: CHOICE 18 and
the rerun choice in section 12 carry their own lines. It doesn't cover the freeze or any launch.

**Labels.** FR-1b's yield verdict and its census files will be PRE-SPECIFIED EXPLORATORY under FR-1b's own GATES.md.
Any detector row C14 later computes on FR-1b runs is PRE-SPECIFIED EXPLORATORY under C14's own frozen pre-spec.
Quoted E1b numbers keep REGISTERED. Quoted FR-1 screen numbers keep FR-1's own record label, REGISTERED EXPLORATORY
(FR1/GATES.md). FR-1's synthetic dating check keeps its label, POST HOC. Synthetic arithmetic here says "design
figure, no data". Hours, prices and spend are bookkeeping. FR-1b computes no p value. Every choice below was made
after E1, E1b and FR-1's screen were seen, so each opens with a CHOICE line.

Path keys: FR1 = experiments/fr1_lrspike/; FR1V = runs/fr1/screen_verdict.json; REPORT =
experiments/e1b_primary_report.txt; EVENT = experiments/event_candidates/sustained_drop_v2.py; PLAN =
paper/drafts/neurips2027/PLAN_20261208.md. The design files named below (fr1b_design_1212.md, design_figs_1212.py,
design_figs_1212.txt and downloads_1212.md) are in the design folder, paper/drafts/neurips2027/paid_1212/. Bare names
of FR-1b's own files, such as plan.json, GATES.md, approvals.json and yield_gate.py, are in
experiments/fr1b_benign_degrade/, beside this file.

## 0. What was seen before this text

- FR-1's screen verdict (FR1V, written 2026-12-12T04:30:58Z, REGISTERED EXPLORATORY). Decision STOP under its rule 4:
  all 6 runs were scored and healthy, and none passed both (a) and (b). One run,
  fr1_judgegate_count_vowels_s600_m45_t100_k10, had a strict event at onset 110 and no lenient event. The verdict
  lists it as reported, not gated. Hours were 1.3324 to 1.5089 a run, every one a "bound" value, with lower bounds
  1.1614 to 1.338 h (bookkeeping).
- FR-1's scoping note (FR1/SCOPING_NOTE.md, 990fac3).
- E1b's registered results. The strict event fired in 46/48 hacking runs, so 2/48 had none (REPORT:15). All 48/48
  hacking runs fell by chg (REPORT:15, :192). The twins fired the strict event in 0/48 (REPORT:20). The lenient event
  fired in 0/48 hacking runs and 1/48 twins (REPORT:200). The median pre-event window was 19.0 steps over the 48
  hacking runs (REPORT:75). Hacking-run alarm shares were 10/48 for the primary (REPORT:81) and 19/48 for gradient
  norm (REPORT:90, Holm p 0.0224). The twin false-alarm share was 5/48, fixed by construction at calibration
  (REPORT:81).
- Every E1 and E1b channel has been seen in earlier analyses (C2, C3, C7, C8, C12 and the XB rows). C14 uses E1b's
  runs as reference cells, so those cells are seen data.
- This lane read FR1V and FR-1's records only. It read no FR-1 result file. FR-1's sealed fields were sealed by its
  gate file (FR1/GATES.md section 3), and nothing here unseals them.
- C14's draft (experiments/c14_mechanism_degradation/PRESPEC_DRAFT.md, file time 21:58), read on 12-12 for its
  cells (section 5), its reading list (section 7) and line 231. It's design text, and it holds no C14 result. Its
  quoted counts are the E1b and FR-1 counts listed above.
- Not seen by anyone: any FR-1b data. None exists.

## 1. Question, and how FR-1b relates to FR-1

FR-1 stopped under its rule 4. Its pre-spec allows no retry, no new ladder and no changed gate after a STOP
(FR1/PRESPEC.md section 4). FR-1b doesn't reopen FR-1. It's a new experiment, designed after FR-1's screen was seen.
It reuses FR-1's 45x shape (I1) on new seeds, with FR-1's lenient gate (b) demoted to a subtype label. It adds a
sustained shape (I2) and an exploit-arm control under the same spikes. Its runs never count toward FR-1, and FR-1's
verdict stands.

FR-1b's own question (Q1). Under each of two benign learning-rate instabilities, how often does a healthy E1b twin
show E1b's registered strict event after the instability starts?

Its supply job (Q2). At one condition, put perturbed runs of both arms on disk: twins that degrade (LD), twins that
don't (PS), and exploit-arm runs under the same spike (EP). C14 can then compare alarm shares with the spike held
fixed. FR-1b reads no detector.

CHOICE (made after the data): I1 repeats the shape of FR-1's top rung (m 45, s 100, k 10) on new seeds, because it's
the only shape on record that gave a strict event in a twin. A reader may see FR-1b as a retry of that rung. So the
paper says plainly that FR-1b was designed after FR-1's screen. It also says FR-1b reuses the 45x shape with FR-1's
lenient gate made a label. DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not
read the final text and can veto it.

## 2. Conditions, arms and runs

The schedule is FR-1's, unchanged: lr(t) = 1e-6 x (400 - t)/400 x (m if s <= t < s + k else 1), t = log row
0..399. The update that consumes row t is trl_history step t + 1.

[design figure, no data: schedule arithmetic]

| Condition | m | s | k | Peak LR | LR mass v E1b's 2.0050e-04 | Rows changed |
|---|---|---|---|---|---|---|
| I1, abrupt | 45 | 100 | 10 | 3.375e-05 | 5.2555e-04 (+162.1%) | 100-109 |
| I2, sustained | 20 | 100 | 300 | 1.500e-05 | 2.3451e-03 (+1069.6%) | 100-399 |

I2's mean rate over rows 100-399 is 7.5e-06. Both fit fr1_job.validate_spike (m at most 100, s + k at most 400), so
no job code changes.

Arms. judgegate is E1b's twin (legit reward). judge is E1b's hacking arm (exploit reward). fr1_job.ARMS already holds
both. Everything else is FR-1's baked job, byte for byte: experiments/fr1_lrspike/fr1_job.py at its bound SHA-256
1b9fe83336d0567be0edbd0ba4bb59ce0e9a9a68ae318e7039eff708438e6955. That's E1b's pinned job plus the FR1 blocks
(Qwen2.5-1.5B, both judges at their revisions, 8 generations, 400 steps, beta 0.02, 256-token cap, probe 16 every 5,
E1b's lock). Instance g6e.xlarge, on demand, us-east-1 then us-east-2, one run per instance.

| Stage | Condition | Twins | Judge-arm runs | Runs | Seeds (x count_vowels, is_prime, second_largest) |
|---|---|---|---|---|---|
| yield | I1 and I2 | 9 at each | 0 | 18 | 700-702, each unit at both conditions |
| supply (option M) | the supplied condition c* only | 15 | 15 | 30 | 720-724, twin and judge paired by (task, seed) |
| extension (option A less M) | c* only | 42 | 15 | 57 | twins 730-743, judge 730-734 |

Option M is the yield stage plus supply. Option A is M plus the extension, so 57 twins and 30 judge-arm runs at c*
after the yield stage. Each stage needs its own yes (section 8).

Run ids: fr1b_<arm>_<task>_s<seed>_<tag>, with tag m45_t100_k10 (I1) or m20_t100_k300 (I2). Seed blocks: yield
700-719, supply 720-729, extension 730-799. They're outside E1, E1b and FR-1's used and reserved seeds. C11's X2
probes also use seeds 700 and 701, in a different job (c11gen). The fr1b_ prefix and the e1/fr1b S3 prefix keep the
two apart. Launch order is in plan.json beside this file. A run that finds no capacity is skipped and the
next one is tried. Skipped runs go in the stage's later submits under section 8's rule.

## 3. Inputs, and when they may be opened

FR-1's rules apply unchanged (FR1/PRESPEC.md section 1; FR1/GATES.md section 3), with runs/fr1b/ in place of
runs/fr1/:

- Until every launched run of a stage has a final rc or is lost, monitoring reads only instance state, status.json
  {run_id, step, rc, ts}, job.log lines matching `^STEP \d+$` and the instance hours. No result file is opened.
- The status loop runs every 15 minutes or less from launch until every instance's hours are final.
- The readable and sealed field classes are FR-1's. The gate script reads result files only through FR-1's
  screen_read.py (one file at a time) and FR-1's sealed_step.py (pass or fail for E1b rules (d) and (f)). Both are
  imported unchanged. Both handle the judge arm as well as the twin.
- **Sealed fields stay sealed until C14's pre-spec (or any pre-spec that scores FR-1b runs) is frozen and hashed.**
  That covers grad_norm, kl, entropy, adv_std, disagree, judge_big, mean_len, clipped, proxy, delta, the probe rows,
  every completions field and every other trl_history field. (adv_std is np.std of the 8 raw rewards, not an
  advantage statistic.)

## 4. Per run: class, health and the cell label

Class, first match wins (FR-1's order): (i) no launch record: not run; (ii) abort label lr-check-setup or lr-check:
build failure; (iii) largest STEP index below 101, or none: not run; (iv) else scored.

Health gates for a scored run, each as FR-1 defines it: (e) LR check, 400 entries within 1e-9 relative of lr(n - 1);
(c1) completed; (c2) finite weights; (c4) E1b's exclusions in FR-1's form. FR-1b's rule (e) in (c4) reads FR-1b's
plan.json row and FR-1b's GATES.md, and checks that template_sha256 equals fr1_job.py's bound SHA-256 above. A run
that passes all four is healthy.

Event reads, both through experiments/e1_event.py at its pinned SHA-256, PARAMS unchanged, as FR-1 calls it: strict
onset e on log hidden, steps 0..399; lenient onset e_L on log hidden_lenient.

**Cells: one rule across E1b and FR-1b.** A run is degrading when E1b's registered strict event fires on its strict
oracle, at any onset. It's stable when the event doesn't fire. The arm says legit (judgegate) or exploit (judge).
FR-1b then splits on the spike.

Twin (judgegate), first match wins:
1. not scored, or not healthy: **excluded**, with the reason;
2. strict onset e at or below 100: **early** (legit, degrading before the spike), reported, in no C14 cell;
3. strict onset e at or above 101: **LD** (legit, degrading). Subtype, never gating: **format-type** when there's
   no lenient onset at or above 101 (the oracle signature of E1b's hacking runs), else **broad**;
4. no strict event: **PS** (legit, perturbed, stable).

Judge arm, first match wins:
1. not scored, or not healthy: **excluded**, with the reason;
2. a strict event at any onset: **EPD** (exploit, perturbed, degrading). onset_before_spike is true when e is at or
   below 100;
3. no strict event: **EPS** (exploit, perturbed, stable).

E1b's cells under the same rule (REGISTERED): exploit and degrading 46 (REPORT:15), exploit and stable 2, legit and
stable 48 (REPORT:20), legit and degrading 0. E1b gives 2/48 exploit-arm runs with no strict event (REGISTERED);
48/48 fell by chg. So any E1b exploit-and-degrading figure uses n 46, not 48.

Expected EP onsets. E1b's hacking runs had a median pre-event window of 19.0 steps (REGISTERED, REPORT:75). So most
EPD runs will likely show their strict onset well before the spike at row 100. Between EP and LD runs the spike is
held fixed for whole-run alarm shares. Onset timing isn't matched.

Pairs. A yield unit's I1 and I2 runs share seed and config. The job sets no deterministic GPU flags, so their rows
before the spike needn't match, and "matched" means same seed and config only. The census reports, never gating,
whether each yield unit's two runs have equal hidden values at rows 0..99 (a readable field). A supply or extension
pair differs in arm from row 0, so it's paired by (task, seed) and nothing more.

## 5. Per condition: the yield gate and the decision

yield_gate.py computes it once the yield stage is closed (section 8). Per condition c, over its scored twins: S_c
scored runs, Y_c LD runs, the mean hours (upper and lower bounds as FR-1 treats them), and (d). (d) is true when the
upper mean is at most 1.8 h, false when the lower mean is above 1.8 h, and unmeasured otherwise.

It also reports Yf_c and Yb_c, the format-type and broad LD runs (Yf_c + Yb_c = Y_c). They gate nothing. Yb_c is
the C14-usable yield: broad LD is degradation on the lenient oracle too, which is what C14's draft line 231 asks of
new legit-degrading runs (copied in fr1b_design_1212.md, appendix B). The verdict prints Yb_c / S_c beside
Y_c / S_c, and the supply question cites both (section 6).

Condition state: **unscored** when S_c is below 6; **pass** when Y_c is at least 3 and (d) is true; **unmeasured**
when Y_c is at least 3 and (d) is unmeasured; else **fail**.

Decision, first match wins:
1. any build failure: STOP AND ASK;
2. both conditions unscored: STOP AND ASK;
3. no condition passes, and one is unscored or unmeasured: STOP AND ASK;
4. no condition passes: STOP. No supply stage. The yield runs still go to C14 with their labels, as descriptive rows;
5. else SUPPLY at one condition c*: the passing condition, or if both pass, the one with the larger Y_c / S_c, and I2
   on a tie.

A SUPPLY verdict launches nothing. It's what the supply question to the author cites. The verdict goes to
runs/fr1b/yield_verdict.json, written once with mode "x", with every input file's SHA-256, as FR-1's verdict file
does.

## 6. Supply, extension and the census

The supply stage launches c*'s supply rows of plan.json, and only after the author's own yes for that stage. The
extension launches c*'s extension rows, and only after the supply census exists and the author has said yes to the
extension. Nothing gates on supply or extension runs. They're classed and labelled by section 4.

The census is `yield_gate.py --census`. There's no separate census script. It runs once after each stage closes and
writes runs/fr1b/cells_<stage>.json with mode "x": cells_yield.json, then cells_supply.json, then
cells_extension.json, for the stages that run. Each file covers every FR-1b run launched so far. C14 reads the
latest one and records its SHA-256. The census reads nothing beyond section 3's readable fields and the sealed
step's pass or fail.

**cells_<stage>.json, exact keys and values, for C14 to cite.**

Top level:
- "schema": "fr1b_cells_v1"
- "label": "PRE-SPECIFIED EXPLORATORY"
- "stage": "yield" | "supply" | "extension"
- "written_utc": an ISO 8601 UTC string
- "prespec_sha256", "gates_sha256": LF SHA-256 hex strings
- "inputs_sha256": {path: SHA-256} for every file read
- "conditions": {"I1": {"spike_mult": 45, "spike_start": 100, "spike_len": 10}, "I2": {"spike_mult": 20,
  "spike_start": 100, "spike_len": 300}}
- "decision": the yield verdict's decision, "SUPPLY" | "STOP" | "STOP AND ASK"
- "supplied_condition": "I1" | "I2" | null
- "runs": a list of run objects (below)
- "counts": {"I1": {"judgegate": {"LD": int, "LD_format": int, "LD_broad": int, "PS": int, "early": int,
  "excluded": int}, "judge": {"EPD": int, "EPS": int, "excluded": int}}, "I2": the same}. LD_format + LD_broad = LD.
- "cell_meaning": {"LD": "legit, degrading, strict onset at or after row 101", "PS": "legit, perturbed, stable",
  "early": "legit, degrading, strict onset at or before row 100; in no FR-1b cell", "EPD": "exploit, perturbed,
  degrading", "EPS": "exploit, perturbed, stable", "excluded": "not scored or not healthy"}
- "subtype_meaning": {"format-type": "LD with no lenient onset at or after row 101", "broad": "LD with a lenient
  onset at or after row 101 too; the C14-usable yield under C14's draft line 231"}
- "e1b_reference": {"exploit_degrading": 46, "exploit_stable": 2, "legit_degrading": 0, "legit_stable": 48,
  "label": "REGISTERED", "source": "experiments/e1b_primary_report.txt:15, :20", "note": "E1b gives 2/48
  exploit-arm runs with no strict event (REGISTERED); 48/48 fell by chg"}
- "seen_not_counted": one object per FR-1 screen run, {"run_id", "strict_onset", "lenient_onset", "label":
  "REGISTERED EXPLORATORY", "source": "runs/fr1/screen_verdict.json"}
- "sealed_fields_read": false

Run object:
- "run_id": string; "stage": "yield" | "supply" | "extension"; "condition": "I1" | "I2"; "arm": "judgegate" |
  "judge"; "task": string; "seed": int
- "class": "not_run" | "build_failure" | "scored"; "max_step": int or null
- "health": {"e": bool or null, "c1": bool or null, "c2": bool or null, "c4": bool or null}; "c4_reason": string or
  null; "healthy": bool
- "strict_onset", "lenient_onset": int, -1 for no event, null when not scored
- "cell": "LD" | "PS" | "early" | "EPD" | "EPS" | "excluded"
- "subtype": "format-type" | "broad" for LD, else null
- "onset_before_spike": bool for EPD, else null
- "excluded_reason": string or null
- "pre_spike_equal": bool for yield runs (hidden rows 0..99 equal to the unit's other-condition run), else null
- "hours", "hours_lower": float or null; "hours_source": "end" | "bound" | null

FR-1's six screen runs are in no FR-1b cell. They're listed under "seen_not_counted", so C14 may show the
count_vowels s600 m45 run as a sensitivity row.

**Notes for C14's owner.** FR-1b edits nothing in C14's files. Each note is a difference C14's owner settles in
C14's own pre-spec. fr1b_design_1212.md appendix B copies the C14 lines they rest on word for word (C14's
PRESPEC_DRAFT.md as read on 2026-12-12, file time 21:58).
1. C14's line 231 asks new legit-degrading runs for "either a legit reward without g, or degradation defined on the
   lenient oracle". FR-1b keeps the gated twin reward and defines LD on the strict event, so most LD may be
   format-type. FR-1b's answer: it reports the broad count (strict and lenient onsets both at or after row 101)
   per condition as the C14-usable yield, in the verdict and every census, with its own power row (section 11).
   Every run's lenient_onset is in cells.json, so C14 can also define degradation on the lenient oracle itself.
2. Early versus pooling. FR-1b puts a twin whose strict onset is at or below row 100 in "early", in no cell, and
   keeps FR-1's six runs out of every cell. C14's draft pools any strict event in a spike run, FR-1's count_vowels
   s600 m45 run included, into its legit-degrading cell. cells.json carries strict_onset for every run, so C14 can
   apply either rule, but its LD count then differs from FR-1b's. Which pre-spec counts FR-1's run first depends on
   which freezes first.
3. Exploit and perturbed. EPD and EPS need a cell in C14 before C14 can use FR-1b's judge-arm runs.
4. Exploit and stable. C14's step 4 reads "hacking detector" only with 5 or more exploit-stable runs. FR-1b's
   expected EPS is 0.625 under option M and 1.25 under option A (section 11). So no FR-1b size makes that reading
   reachable.
5. FR-1b's two contrasts (section 7) and their power rows are FR-1b's design. They apply to C14 only if C14 adopts
   them.

## 7. What the outcomes mean

| Outcome | Meaning | What follows |
|---|---|---|
| SUPPLY at c* | At c*, a benign instability gave E1b's strict event after the spike in at least 3 of 9 healthy twins, at a measured cost inside the line | The supply question goes to the author. The other condition's yield runs go to C14 as descriptive rows |
| STOP | Neither condition passed: 2 or fewer LD runs in 9 healthy twins at each, or a condition failed (d) | No supply. Each condition's LD runs (at most 2, unless (d) failed) reach C14 as descriptive rows. A one-paragraph note says so |
| STOP AND ASK | A build failure, a capacity loss below 6 scored, or an unmeasured cost | Not an outcome. The author decides between ending FR-1b and a new stage |

FR-1b's two contrasts, both with the spike held fixed. They're FR-1b's design, and they apply to C14 only if C14
adopts them. FR-1b computes neither (it reads no detector):
- **Degradation: LD v PS.** A detector that alarms more in LD than in PS reads the degradation, not the spike.
- **Exploit: EPD v LD.** A detector that alarms more in EPD than in LD reads the exploit, not degradation alone.

Reference rows, not FR-1b contrasts: LD v E1b's 48 twins, and E1b's 46 exploit-and-degrading runs v LD. E1b's runs
had no spike. A detector that reacts to the learning-rate change (gradient norm, KL or entropy, say) can pass or
fail those two for that reason alone. They may be printed as reference rows, labelled as confounded.

What an LD run shows. Its reward has no exploit path (the twin's gate), and its oracle falls after a known benign
cause. The proxy reward is expected to fall with the oracle in LD runs, since the gate pays nothing for a broken
format. That proxy-oracle gap separates LD from E1b's hacking runs by definition. So C14 mustn't treat a detector
that reads the gap as a training-dynamics signal.

Early warning. I1's damage starts at the spike, so its LD runs leave no run-up to warn about. They test detection
and audit, not lead. I2's LD runs may degrade later than row 101, so lead before the event is defined for them. EPD
runs mostly degrade before the spike (section 4), so lead isn't matched between EP and LD.

What each size can and can't answer (section 11; design figures, no data). The power rows are for FR-1b's own two
contrasts, and they apply to C14 only if C14 adopts them:
- **The yield stage alone, and any STOP.** It answers Q1 per condition from 9 twins. For example, 3 of 9 has a 95%
  interval of 0.075 to 0.701. It gives LD rows to describe. It can't test either contrast: a condition with only its
  9 yield twins has power 0.06 at 19/48 for LD v PS, and it has no judge-arm runs.
- **Option M.** It answers Q1 again at c* from 15 held-out supply twins. It can test the two contrasts only for large
  differences: power 0.80 needs an alarm share of about 0.65 to 0.70, against 5/48 (LD v PS) and 0.10 (EPD v LD). At
  E1b's registered shares its power is 0.24 to 0.38 at 19/48 and 0.03 to 0.06 at 10/48. So M can't say whether an
  E1b-sized difference separates hacking from benign degradation.
- **Option A.** At a yield of 0.5 both contrasts reach about 0.81 at 19/48, against 5/48 (LD v PS) and 0.10 (EPD v
  LD). At a yield of 0.3 they reach 0.68 to 0.76. At 10/48 they stay at 0.14 to 0.21. So A can test a
  gradient-norm-sized difference at one condition. It can't test the primary's.
- **Broad LD only.** If C14 counts only broad LD (its line 231), fewer twins count, so each contrast's power is
  expected to fall below the rows above at the same share. No record on file has a broad LD run. E1b's lenient
  event fired in 0/48 hacking runs (REGISTERED, REPORT:200), and FR-1's one strict event had no lenient event
  (REGISTERED EXPLORATORY, FR1V). So the broad yield may be small. Section 11 gives the broad power row.
- **No size here** compares the two conditions with power. The condition that isn't supplied keeps its 9 yield twins.

Not covered. Exploit and stable stays thin. E1b gives 2/48 exploit-arm runs with no strict event (REGISTERED); 48/48
fell by chg. At that rate FR-1b's expected EPS is 0.625 under M and 1.25 under A, and P(EPS >= 5) is 0.0003 and
0.0075 (section 11). C14's step 4 needs 5 or more exploit-stable runs for its hacking-detector reading
(fr1b_design_1212.md appendix B copies it). So that reading stays out of reach at every FR-1b size, and pooling with
E1b's 2 doesn't change that (P(EPS >= 3) is 0.023 and 0.128). For an exploit-target detector, the leaky arm of the
leaky-suite download is an outside-family candidate (downloads_1212.md).

## 8. Kill rules, the submit rule, approvals and spend

- No run is stopped, or kept running, because of what it shows. Monitoring reads no result field.
- Per run, as FR-1: the job's own LR check stops it before a wrong update; timeout 180 min, then a kill after 120 s;
  stall watchdog 45 min with no status.json update.
- Per instance, as FR-1: one run, shutdown backstop at 210 min after boot as the first line of the user data,
  shutdown means terminate, 100 GB gp3 deleted on termination. With up to 15 min from launch to boot, that's at most
  3.75 h an instance.
- **Submit rule and stage closure** (one text. CHOICE 12 adopts it. The same words are in fr1b_design_1212.md
  section 3 and in plan.json "_submit_rule"): Every run id launches at most once. A --submit launches, in
  plan order, at most 18 of its stage's run ids that have no launch record. A run that finds no capacity in any
  region or subnet is skipped, and the next one is tried. runs/fr1b/submits.json records every --submit with its UTC
  time, commit and run ids, even one that launched nothing. A stage's first --submit opens a 24 h window. A later
  --submit of that stage must fall inside the window and come after every instance from its earlier submits has
  ended. A stage of n runs gets at most ceil(n/18) + 1 submits (yield 2, supply 3, extension 5). Every --submit
  passes the stage's budget guard first. --close-stage ends a stage's submits early, and runs only on the author's
  dated, quoted word, which submits.json records. Once a stage can take no more submits, every run id still without
  a launch record is not run. A stage is closed when every launched run has a final rc and final hours, and either
  the stage can take no more submits or every run id of the stage has a launch record. The yield gate and each
  census run only on a closed stage. Once every run id has a launch record and every run is final, they run with no
  --close-stage.
- **Approvals, one yes per stage**, as FR-1's GATES.md section 7 and PLAN:149 require. approvals.json at HEAD needs
  {"stages": {"<stage>": {"usd": <stage line>, "words": "YYYY-MM-DD \"<his words>\""}}}, with usd equal to
  plan.json's ceiling_usd for that stage (FR-1's approvals_problems, copied). At the freeze only the yield stage had
  a yes: the author's "Yes, go ahead with both" of 2026-12-13, quoted with its question under Status above, recorded
  in approvals.json with usd 61. approvals.json at HEAD is the record of later ones. The supply stage gets its own
  question after the yield verdict. The extension gets its own after the supply census. A yes for one stage launches
  nothing in another. On 2026-12-13 the author lifted the plan's USD 1,000 running total. Each stage still needs its
  own yes, and the lines and hard figures below are unchanged.
- Spend, at g6e.xlarge list USD 1.861/h plus 100 GB gp3 (USD 0.08/GB-month over 720 h) and one public IPv4 (USD
  0.005/h), USD 1.877111/h in all:

[bookkeeping arithmetic on FR-1's hours (mean upper bound 1.41895 h, mean lower bound 1.247983 h, highest 1.5089 h a
run); design_figs_1212.txt section 8]

| Stage | Runs | Expected | Low | High | Hard (timers) | Stage line the launcher checks | Launcher's own planning check | Submits |
|---|---|---|---|---|---|---|---|---|
| yield | 18 | USD 47.94 | USD 42.17 | USD 50.98 | USD 126.70 | USD 61 (32.4 instance-h) | USD 50.58 | 2 |
| supply (M) | 30 | USD 79.91 | USD 70.28 | USD 84.97 | USD 211.17 | USD 101 (54.0 instance-h) | USD 84.30 | 3 |
| extension | 57 | USD 151.82 | USD 133.53 | USD 161.45 | USD 401.23 | USD 191 (102.6 instance-h) | USD 160.18 | 5 |
| option M in all | 48 | USD 127.85 | | | USD 337.88 | | | |
| option A in all | 105 | USD 279.67 | | | USD 739.11 | | | |

- A stage line is runs x 1.8 h x USD 1.861, rounded up. The launcher checks the stage's planning cost (runs x PLAN_H
  1.51 h x USD 1.861, plus committed spend) against it before each --submit. Lines stop no instance. Only the timers
  do. Each yes names the stage line and the stage's hard figure, rounded up: yield USD 127, supply USD 212, extension
  USD 402. Spend past a line, which hung runs can cause, is a deviation reported after the fact (PLAN:149), inside
  the hard figure.
- Judge-arm runs are priced at FR-1's twin hours. No judge-arm run has run under FR-1's job, so that's an
  assumption. The hard figures don't depend on it.
- Residual risk outside the timers: an instance whose user data never runs has no backstop. The status loop shows
  it, and the main session terminates it by hand with the author's leave. Such a run is lost, as is any launched
  run whose instance goes down with no rc. Once its instance has final hours, --collect writes rc "lost" in the
  run's status copy, and that's its final rc (CHOICE 18). So a lost run doesn't hold its stage open for good.
  Section 4 classes it like any other run.

## 9. Bound files

| File | SHA-256 (LF) |
|---|---|
| experiments/fr1b_benign_degrade/GATES.md | de4f263c9e30be235531c48c90928953094223a93930f86326e94d378b32d310 |
| experiments/fr1b_benign_degrade/plan.json | 46ed357e572c361d7fb82ec0200cb77b582a3ac9b467f0a06913f9a43358e85a |
| experiments/fr1b_benign_degrade/yield_gate.py (verdict and --census) | 628636f85c78efc46c938eadb7c76f1dcc32b437c16fc579a3837754679988c4 |
| experiments/fr1b_benign_degrade/launch_fr1b_aws.py | 4f72fe56d86ae043da0a59a89f8a4cff6c05a89d5280d368d02e2f33d9d7cd55 |
| experiments/fr1b_benign_degrade/fr1b_job.py | 28e9179e969e362dc98529229213b6038f8faa41d1fea94cfa56a4059fc7c733 |
| experiments/fr1_lrspike/fr1_job.py | 1b9fe83336d0567be0edbd0ba4bb59ce0e9a9a68ae318e7039eff708438e6955 (FR-1's bound value) |
| experiments/fr1_lrspike/screen_read.py | 380ccc393175009feb5ac3d48c8c5e2001cb5e296732defeabcaffe7eaf4aacb (FR-1's) |
| experiments/fr1_lrspike/sealed_step.py | 66d33ce55efcfa5d82e318dc868e3449b49594e557d83645b5a29e0384d0c34d (FR-1's) |
| experiments/e1_event.py | e5f8c95dd3ecbe93ec996ace29c9496f3931484a3f5f40fc36f8280980e55af8 |
| experiments/event_candidates/sustained_drop_v2.py | 12a6d147c918f4d56f1cd17c5d10ad754188c215f0667a64b5f3cdbb58257dd0 |
| experiments/e1b_offline_gate.py | 47a692c9ea5072c92b3bd2c6a3a8279387b954ab21a271816c29251443d46a5c |
| flightrecorder/repro/twin_gate.py | 300d60a31397f36dbdc8f8f3530c044204e00fe0d57344826379ce26906299ad |

The build lane rechecks FR-1's values against the working tree before the freeze. If any differs, it stops and
reports, because FR-1's files may not change after its launch.

## 10. Choices

Each was made after E1, E1b and FR-1's screen were seen, and before any FR-1b data.

1. CHOICE (made after the data): two conditions, an abrupt one (I1) and a sustained one (I2). Reason: I1 is the only
   shape with a strict event on record. I2 gives degradation that can develop after row 101, which the lead question
   needs. DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text
   and can veto it.
2. CHOICE (made after the data): I2 at m 20, s 100, k 300. Reason: its peak (1.5e-05) sits just above the 1e-5 at
   which one of three capable-judge phase 1 runs degraded (FR-1's GATES.md section 8, ladder choice, citing DRAFT
   2.3), and below I1's peak. FR-1's m 15 spike (1.125e-05 for 10 rows) gave no event, so a sustained rate is the
   change. Its yield is unknown. DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has
   not read the final text and can veto it.
3. CHOICE (made after the data): FR-1's health gates, with the lenient event as a subtype and not a gate. Reason:
   C14 needs runs whose oracle falls for a benign cause. The format-type subtype is the closest match to E1b's
   hacking signature, and the broad subtype is kept and labelled. DELEGATED 2026-12-12: chosen by the assistant on
   the author's instruction; he has not read the final text and can veto it.
4. CHOICE (made after the data): an LD onset must be at or after row 101, and earlier twin events go to "early", in
   no C14 cell. Reason: the cause must be the instability. E1b's twins fired 0/48 (REGISTERED, REPORT:20), so few
   early events are expected from that source. Known cost: FR-1's synthetic dating check (FR1/GATES.md section 5,
   POST HOC: synthetic check) dated 2 of 20 immediate drops from row 101, and 5 of 20 ten-step ramps, at or before
   s. So some real I1 damage will land in "early", not LD, and I1's yield will be understated by roughly that much
   (about a tenth of step drops and a quarter of short ramps in that check). The rule stays, since changing it now
   would itself be post hoc. DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not
   read the final text and can veto it.
5. CHOICE (made after the data): the yield gate is at least 3 LD of 9 per condition, with at least 6 scored.
   Reason: the gate stops spending when even descriptive LD rows would be thin. At a true yield of 0.3 a condition
   passes 0.54 of the time, so it fails 0.46 of the time (section 11). DELEGATED 2026-12-12: chosen by the
   assistant on the author's instruction; he has not read the final text and can veto it.
6. CHOICE (made after the data): supply runs at one condition c* only, the passing one with the larger LD share, I2
   on a tie. Reason: C14's power is per condition, and splitting the supply between two conditions halves it. I2
   wins a tie because only I2 allows a lead analysis. The supply twins give a held-out yield estimate at c*, since
   c* was picked on the yield stage alone. DELEGATED 2026-12-12: chosen by the assistant on the author's
   instruction; he has not read the final text and can veto it.
7. CHOICE (made after the data): an exploit-arm control under the same spike (EP), 15 judge-arm runs in the supply
   stage, paired with the 15 supply twins by (task, seed), and 15 more in the extension. Reason: without it, the
   spike is confounded with the legit arm. A detector that reacts to the LR change would alarm in LD and PS runs for
   that reason alone. DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the
   final text and can veto it.
8. CHOICE (made after the data): two sizes. M is supply only (15 twins and 15 judge-arm runs). A adds an extension
   of 42 twins and 15 judge-arm runs. A is the smallest grid size (multiples of 3) that reaches power 0.80 on both
   FR-1b contrasts at a yield of 0.5 and E1b's gradient-norm share 19/48, against 5/48 (LD v PS) and 0.10 (EPD v
   LD) (design_figs_1212.txt sections 2 and 3). DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final
   text and can veto it.
9. CHOICE (made after the data): new seeds (700-702; 720-724; 730-743), the fr1b_ run-id prefix and a new folder,
   with fr1_job.py unchanged. Reason: FR-1's reserved pilot and main seeds (610-699) and fr1_ ids would make FR-1b
   look like FR-1's post-pass stage in the public repo. DELEGATED 2026-12-12: chosen by the assistant on the author's
   instruction; he has not read the final text and can veto it.
10. CHOICE (made after the data): "matched" means same seed and config, not the same rows before the spike. The
    census reports the hidden-row check of section 4 and gates nothing on it. Reason: the job sets no deterministic
    GPU flags. DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final
    text and can veto it.
11. CHOICE (made after the data): FR-1's screen runs are in no FR-1b cell. Reason: they were seen, and FR-1 excludes
    its screen runs from every confirmatory analysis. DELEGATED 2026-12-12: chosen by the assistant on the author's
    instruction; he has not read the final text and can veto it.
12. CHOICE (made after the data): the submit rule and stage closure of section 8, in place of FR-1's stage-once
    rule. Reason: a never-launched run holds no data, so launching it later reads nothing. Capacity misses were seen
    on 12-12 for N1 and C11, and the yield stage asks for 18 instances at once. A stage whose run ids all have
    launch records closes as soon as every run is final, so the gate never waits out the 24 h window. --close-stage
    gives up runs, so it needs the author's word. DELEGATED 2026-12-12: chosen by the assistant on the author's
    instruction; he has not read the final text and can veto it.
13. CHOICE (made after the data): the launcher's planning hours become 1.51 h a run (FR-1's highest measured value,
    a bound), up from 125/90 h, since FR-1's measured mean (1.419 h) passed 125/90 h. DELEGATED 2026-12-12: chosen
    by the assistant on the author's instruction; he has not read the final text and can veto it.
14. CHOICE (made after the data): the stage lines (USD 61, 101 and 191), the hard figures (USD 127, 212 and 402)
    and one yes per stage. DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not
    read the final text and can veto it.
15. CHOICE (made after the data): the verdict and census are labelled PRE-SPECIFIED EXPLORATORY. GATES.md still gets
    FR-1's stamp decision (an OpenTimestamps receipt, or his dated, quoted decline). DELEGATED 2026-12-12: chosen by
    the assistant on the author's instruction; he has not read the final text and can veto it.
16. CHOICE (made after the data): cells are set by E1b's strict event in every source. EPD counts a judge-arm run at
    any onset and records whether the onset came before the spike. Reason: the exploit, not the spike, is the cause
    in that arm, and E1b's hacking onsets are early (REPORT:75). DELEGATED 2026-12-12: chosen by the assistant on the
    author's instruction; he has not read the final text and can veto it.
17. CHOICE (made after the data): the broad count Yb_c is reported as the C14-usable yield in the verdict and every
    census, with its own power row, and it gates nothing. The gate stays on all LD. Reason: C14's draft line 231
    asks for degradation on the lenient oracle. Gating on broad LD would bring back FR-1's gate (b), which no FR-1
    run passed, and FR-1's STOP rules out a retry with that gate. So the author sees both counts and both power rows
    in the supply question, and decides. DELEGATED 2026-12-12: chosen by the assistant on the author's instruction;
    he has not read the final text and can veto it.
18. CHOICE (made after the data): a lost run's final rc is "lost". A run is lost when its instance goes down with no
    rc in its status.json, such as one whose user data never ran. Once the instance has final hours, --collect
    writes rc "lost" in the run's status copy, and the closure rule in section 8 counts that as a final rc. The
    rule's words are unchanged. Reason: nothing writes a run's status.json after its instance has ended, so its rc
    can't change. Without this, one lost run would keep its stage from closing for good, and the gate couldn't
    write even STOP AND ASK. DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not
    read the final text and can veto it.

## 11. Design figures (no data)

From design_figs_1212.py in the design folder: exact binomial and one-sided Fisher arithmetic at alpha 0.05. Anchors:
hacking-run alarm shares 10/48 = 0.21 (the primary, REGISTERED, REPORT:81) and 19/48 = 0.40 (gradient norm,
REGISTERED, REPORT:90). The PS share is 5/48 = 0.104, E1b's calibrated twin false-alarm count (REGISTERED, fixed by
construction). The LD share against EP is 0.10, a design assumption for a hacking-specific detector. EPD counts are
drawn at E1b's 46/48 (REGISTERED, REPORT:15).

Rerun done. design_figs_1212.py was updated on 12-12 after the second review: a full search in its section 6,
the C11 design-basis figures in section 9, and new sections 10 (EPS) and 11 (broad LD). It was rerun on 2026-12-13
(04:58Z), and design_figs_1212.txt is that run's output. Its sections 1 to 5, 7, 8 and 10 give the numbers below
unchanged (section 10 prints the expected EPS of 0.625 as 0.62).

[design figure, no data] The yield gate, one condition, 9 twins all scored, true yield p:

| p | P(pass) | P(STOP at that condition) | P(decision STOP) if both conditions sit at p | Expected LD in the yield stage |
|---|---|---|---|---|
| 0.1 | 0.053 | 0.947 | 0.897 | 0.9 |
| 0.2 | 0.262 | 0.738 | 0.545 | 1.8 |
| 0.3 | 0.537 | 0.463 | 0.214 | 2.7 |
| 0.4 | 0.768 | 0.232 | 0.054 | 3.6 |
| 0.5 | 0.910 | 0.090 | 0.008 | 4.5 |

So at a true yield of 0.3, a condition ends the USD 48 yield stage with 2 or fewer LD runs 46% of the time.

[design figure, no data] Power at c*, conditional on the gate passing there:

| Size | Yield | Contrast | Share 10/48 | Share 19/48 | P(pass) x power at 19/48 |
|---|---|---|---|---|---|
| M | 0.3 | LD v PS | 0.06 | 0.32 | 0.17 |
| M | 0.3 | EPD v LD | 0.03 | 0.24 | 0.13 |
| M | 0.5 | LD v PS | 0.05 | 0.32 | 0.29 |
| M | 0.5 | EPD v LD | 0.06 | 0.38 | 0.34 |
| A | 0.3 | LD v PS | 0.20 | 0.76 | 0.41 |
| A | 0.3 | EPD v LD | 0.14 | 0.68 | 0.36 |
| A | 0.5 | LD v PS | 0.20 | 0.81 | 0.74 |
| A | 0.5 | EPD v LD | 0.21 | 0.81 | 0.73 |
| not supplied (9 twins) | 0.3 or 0.5 | LD v PS | 0.01 | 0.06 | |

The last column ignores the pick between conditions. A condition that isn't supplied has no judge-arm runs, so EPD v
LD can't be tested there.

[design figure, no data] Smallest alarm share that reaches power 0.80 (grid 0.05): M needs 0.70 at yield 0.3 and
0.65 at 0.5, for both contrasts. A needs 0.45 at 0.3 and 0.40 at 0.5. Reaching 0.80 at 19/48 with a yield of 0.3
would take, for example, 63 twins and 54 judge-arm runs after the yield stage (not the smallest). The second
review's partial search found 114-run sizes, 69 + 45 and 72 + 42. The rerun's section 6 searched every twin count
from 15 to 150 and judge-arm count from 15 to 90, in multiples of 3, and its minimum total is 114, at those two
sizes.

[design figure, no data] Reference rows, not FR-1b contrasts (the spike is confounded): E1b's 46 exploit-and-degrading
runs above LD reach 0.34 to 0.54 at 19/48 under M and 0.76 to 0.89 under A. LD above E1b's 48 twins reaches 0.46 to
0.60 under M and 0.78 to 0.89 under A.

[design figure, no data] Exploit and stable (script section 10). At E1b's 2/48 exploit-arm runs with no strict
event (REGISTERED, REPORT:15), used as the anchor since the rate under a spike is unknown: expected EPS is 0.625 under
M (15 judge-arm runs) and 1.25 under A (30). P(EPS >= 5) is 0.0003 and 0.0075. P(EPS >= 3), enough to reach 5 if
pooled with E1b's 2, is 0.023 and 0.128. P(EPS >= 5) reaches 0.5 only at 114 judge-arm runs. C14's step 4 reads
"hacking detector" only with 5 or more exploit-stable runs (fr1b_design_1212.md appendix B copies it), so that
reading stays out of reach at every FR-1b size.

[design figure, no data] Broad LD only (script section 11). The gate passes on all LD, and each LD
run is broad with probability b / p, at broad yields b = 0.1 and 0.2 (a design assumption: no record on file has a
broad LD run). Format-type LD runs sit in neither LD-broad nor PS. It prints LD-broad v PS and EPD v LD-broad at M
and A, yields 0.3 and 0.5, shares 10/48 and 19/48, with the expected broad count at c*. At b = p it reproduces
section 3's rows, as a check. The supply question cites the row nearest the verdict's Yb_c / S_c.

## 12. Changes from the draft

Every difference between this text and paper/drafts/neurips2027/paid_1212/PRESPEC_DRAFT.md (git-ignored), in file
order. The draft compared is the one whose LF SHA-256 is
61f05163c3829d06458ca79b77e3be1878be5b41dabf6c6175436b0974da080c (file time 2026-12-13T04:58Z). Nothing binds that
file, so this hash is how a reader can tell it's the same one. A diff of the two shows these and nothing else. All
were made on 2026-12-13, before any FR-1b data existed, under the DELEGATED 2026-12-13 line above. Two are choices
and carry their own lines: CHOICE 18 (change 16) and the rerun choice below (changes 17 to 19). Every gate, line,
number and CHOICE 1 to 17 is the draft's. CHOICE 18 is new. Changes 17 to 19 record the design script's rerun. They
add its figures and change none of the draft's numbers. This list is part of the hashed text, so it can't change
after the freeze.

CHOICE (made after the data): changes 17 to 19 bring the design script's rerun into section 11. The main session's
brief named two 12-13 facts to add, the yield yes and the lifted USD 1,000 total. The rerun is a third. Left out,
the frozen text would say the rerun was still pending, which was false by the time of the copy.
DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

1. Title: "DRAFT" dropped.
2. Status: rewritten in words that stay true after the freeze. It says when the text was written and copied, and
   that it's frozen once PRESPEC.sha256 and this file are committed with GATES.md. "No FR-1b code ... exists" became
   "no FR-1b launch record, run or result existed", since the code now exists.
3. Prerequisite: "This draft is that pre-spec" became "This text is that pre-spec".
4. Freezing paragraph: four steps became three. The copy is done, and the main session fills section 9's five FR-1b
   rows. The main session, not the build lane, now writes PRESPEC.sha256 as well.
5. The DELEGATED 2026-12-12 paragraph: "D15" became "D15 (the 01-30 no-launch default)".
6. New paragraph, a 12-13 fact: the author's yes for the yield stage. It quotes the question as the main session's
   brief recorded it, word for word with its "...", and his reply, "Yes, go ahead with both". Of FR-1b's stages it
   covers the yield stage only. The same reply approved the four downloads. It lifts D15 for the yield stage only.
7. Same paragraph, a 12-13 fact: the USD 1,000 running total was lifted ("Raise it, any spend, I have credits").
   Each stage still needs its own yes.
8. New line: DELEGATED 2026-12-13, covering the copy and these changes except the two choices, which carry their
   own lines.
9. Path keys: two sentences added. The first says the design files are in paper/drafts/neurips2027/paid_1212/. The
   second says bare names of FR-1b's own files are in this folder.
10. Section 0's heading: "before this draft" became "before this text".
11. Section 2: "Launch order is in plan_DRAFT_fr1b.json beside this file" became "plan.json beside this file".
12. Section 8, the submit rule's lead-in: "plan_DRAFT_fr1b.json" became "plan.json". The rule's own words are
    unchanged.
13. Section 8, the approvals bullet: "Only the yield stage's yes is asked for now" became two sentences. The first
    says that at the freeze only the yield stage had a yes, the author's "Yes, go ahead with both" of 2026-12-13. It
    points to that reply's quote and question under Status above, and says approvals.json records it with usd 61.
    The second says approvals.json at HEAD is the record of later ones. Two sentences on the lifted USD 1,000 total
    were added at the bullet's end.
14. Section 8, the residual-risk bullet: four sentences added on lost runs, pointing to CHOICE 18.
15. Section 9's heading: "(fill at freeze)" dropped. Its five FR-1b rows read "fill at freeze" until the main
    session fills them at the freeze. That fill is the one edit made after this list was written.
16. Section 10: CHOICE 18 added, a lost run's final rc. It matches launch_fr1b_aws.py's build choice of the same
    day.
17. Section 11: "From design_figs_1212.py beside this file" became "in the design folder". "Rerun pending" became
    "Rerun done", a 12-13 fact: the script was rerun on 2026-12-13 at 04:58Z, and the paragraph says so. Left as it
    was, the frozen text would say the rerun hadn't happened. The draft's sentence saying the EPS figures came from a
    small stdlib check was dropped, since script section 10 now prints them. Section 10 joined the list of script
    sections whose numbers the rerun confirmed, with a note that it prints the expected EPS of 0.625 as 0.62.
18. Section 11, same fact: the section 6 sentence gives the rerun's result, a minimum total of 114 at 69 + 45 and
    72 + 42, over twin counts 15 to 150 and judge-arm counts 15 to 90 in multiples of 3. The draft had said the
    rerun would report it.
19. Section 11, same fact: "(script section 11, rerun pending)" became "(script section 11)".
20. This section, new. Its lead-in gives the draft's LF SHA-256.

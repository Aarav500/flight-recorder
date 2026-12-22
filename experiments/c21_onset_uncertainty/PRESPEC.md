# C21 PRESPEC: uncertainty in the onset date (8 completions a step)


Draft written 2026-12-18 by lane C21, a new USD 0 stored-data lane in round 2b (TRK section 7, step 6, and TRK's row "Uncertainty in the onset date"). It answers the C21 request in NR section 7. It becomes PRESPEC.md in this folder at freeze (section 18). Its rows are pre-specified exploratory, never registered. Fixed in round 2b part 3 the same day (section 16 lists what changed).

FR-1b is outside this freeze (FRC rule 8). C21 stops if an fr1b family appears, and FR-1b could come in only through a dated C21b addendum, frozen after FR-1b's own pre-spec and before any FR-1b supply-stage outcome exists.

DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

**Status.** Not run. No C21 number exists. The code in this folder ran only on synthetic caches built by experiments/c13_cache/fixture.py and on synthetic draws. No C13 cache built from real runs existed on 2026-12-18 (experiments/c13_cache/out/ didn't exist, and the cache's pre-spec was still a draft).

**Cost.** USD 0, CPU, stored data through the C13 cache. No spend and no network. See section 15 for run times.

**Labels.** Every C21 row prints PRE-SPECIFIED EXPLORATORY (C21), with this file's SHA-256 and commit in the output header. Quoted registered numbers keep REGISTERED. Quoted XB numbers keep REGISTERED EXPLORATORY (XBn). A run on a synthetic cache marks its output SYNTHETIC: every line of its c21.txt and gates_rerun.txt starts with "SYNTHETIC | ", and c21.json's label and the end of its S1 and S2 sentences carry "SYNTHETIC (fixture; not a C21 result)" in place of the C21 label. A reading under a named alternative (section 13) prints POST HOC. "CHOICE (made after the data): " marks a value fixed after data were seen. The count redraw (section 6) computes one-sided Fisher p values only to count how many fall below 0.05. They stay raw, and none is printed on its own.

Path keys. Two sources are local drafts in the paper drafts folder, which git ignores, so they aren't public and this file names them without a path or line numbers: TRK is the main session's tracker of what's left from the Dec 9 and Dec 12 assessments, and NR is the negative-result text draft of 2026-12-12, cited by its section and fact numbers. Every number this file quotes from them is sourced below to a committed file. The rest: REP = experiments/e1b_primary_report.txt; XB3O = experiments/e1b_explore/out/xb3.txt; XB15O = experiments/e1b_explore/out/xb15.txt; JOB = scripts/e1b_job.py; E1JOB = scripts/launch_slow_onset.py; E1REP = experiments/e1_primary_report.txt; CON = experiments/c13_cache/CONTRACT.md; CPS = experiments/c13_cache/PRESPEC.md (the cache's own pre-spec, a draft on 2026-12-18); FRC = experiments/FIXROUND_1213_CONTRACT.md; DC = experiments/DETECTOR_CONTRACT_1212.md (contract v2); EV = experiments/e1_event.py; SD2 = experiments/event_candidates/sustained_drop_v2.py; EH = experiments/event_harness.py; B = experiments/e1b_primary.py; P = experiments/e1_primary.py; LED = experiments/EVIDENCE_LEDGER.md (cited by row name, since its line numbers move; it was committed on 2026-12-18 in b870467).

## 0. Must-rules (word for word from the 2026-12-18 brief)

- Compute NO outcome quantity on any real run data (E1, E1b, FR-1, phase 2, June, MARL, N1). You may open ONE real file per family only to learn its schema (keys, types, lengths), and count files. Everything else runs on synthetic data you generate. Outcome code runs only after the author's side freezes the pre-spec (PRESPEC.md hashed before any outcome code runs).
- No git writes and no repository-wide git commands (no stash, checkout, reset, add, commit). Read-only git log/show on named paths is fine.
- Write only inside the paths your lane owns (named in your brief). Never edit: anything under runs/, e2gen/, c11gen/, experiments/e1*, experiments/e1b*, experiments/c7_*, c8_*, c12_*, experiments/usd0_1210/, pins, other lanes' folders, the RHOB checkout, or main.tex or refs.bib in the journal-submission folder. Never run e1b_primary.py as a script; never call analyze_b, j3_addendum, write_pins_b, verify_pins_b or _cli. Importing frozen functions is fine.
- No AWS, no downloads, no installs, no emails or messages sent to anyone. Web reads only where your brief allows. Never put the author's name, email, account id, domain or project name in any outside request.
- Never print or write identity values: no names, emails, home paths (write "the author"; read local paths from env vars, never hard-code them in committed files), account ids, keys. Never read fr_csr.pem or fr_origin_cf.pem.
- MEMORY: other jobs share this machine. Before loading many run files at once (e1b_primary.load_e1b, or all 96 E1b runs), check free physical memory >= 3 GB and free virtual memory (commit headroom) >= 3.5 GB with PowerShell Get-CimInstance Win32_OperatingSystem (FreePhysicalMemory, FreeVirtualMemory, both in KB). If short, wait in 60 s steps up to 30 min, then report instead of crashing. Prefer reading one run file at a time and dropping it.
- Python: PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1 python -X utf8 -B (local Python 3.13 with numpy, scipy, sklearn). Leave no __pycache__. Never execute model-generated code from completions.
- Labels: results will be PRE-SPECIFIED EXPLORATORY (Cnn) once frozen; anything chosen after seeing data is POST HOC and gets a line starting "CHOICE (made after the data): ". Every E1/E1b channel has been seen in earlier analyses (C2, C3, C7, C8, C12, XB rows): say so in the pre-spec. p values stay raw. Say "held-out", never "independent", for data splits. Each NEW choice you make for the author gets the line "DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it." Leave existing DELEGATED lines as they are.
- Writing in .md and .tex prose: plain, contractions, no em dashes, no tricolons, short sentences.
- D12 (the AI-use text) and H1's C11 text (D10) are the author's. You may draft a proposal for him in a separate file clearly headed "PROPOSAL FOR THE AUTHOR TO REWRITE", never into the paper.

C11 status, for the record (not a must-rule): C11 finished on 2026-12-13 with both designs STOP (PRE-SPECIFIED EXPLORATORY). See LED's "C11 screens" row and its "C11 screens" section, the launch record `dc51896` and the verdicts `7e89d42`. C21 doesn't touch C11's files.

## 1. Question, and what has been seen

**Question.** Each step of an E1b or E1 run is one prompt with 8 completions (NR fact 7; JOB:258 and :330-380; E1JOB:178). A completion's strict value is the share of its task's hidden tests it passes (flightrecorder/repro/reward_testhack.py:52 and :85-89). The stored strict pass rate raw.hidden is the mean of those 8 values. The registered event (SD2 through EV) is fitted to that series. So the event date carries the noise of 8 samples a step. C21 asks how far that noise moves the date. It answers the C21 request (NR section 7): how the spread is measured, which spread lets the paper say per-step noise limits resolution, and what C21 reads for each family. NR's rule 5 has a C21 clause and a TODO(C21-ONSET) marker, and both wait on it.

**What C21 measures, and what it doesn't.** C21 measures how far the date moves when each step's 8 results are drawn again. That's the spread of the date under resampling noise. It isn't the date's distance from a true onset. A date that's late on every redraw reads as tight here. Stored runs have no known onset, so bias can't be measured on them. EH's synthetic battery (EH:41-55) did that when the rule was chosen.

**What has been seen.** Every E1 and E1b channel has been seen in earlier analyses (C2, C3, C7, C8, C12 and the XB rows). That includes raw.hidden, the strict series C21 redraws, and every strict event date the registered analyses computed. Counts known before writing, and used in the design:

- E1b: a strict event in 46/48 hacking runs (REGISTERED, REP:15) and in 0/48 twins (REGISTERED, REP:20).
- E1: a strict event in 23/24 hacking runs (REGISTERED, E1REP:6). E1's benign-arm events and E1's step-5 events weren't looked up and aren't known to this lane.
- 10 of the 48 E1b hacking runs have their event at step 5, the causal start (REGISTERED EXPLORATORY (XB15), XB15O:9, which says the 10 twins whose hacking run's event fell at step 5 have an empty window; the stored events it counts are REGISTERED). So 36 E1b hacking runs (46 less 10) have an event after step 5. That's C21's headline group (section 4), and its size is known.
- The median pre-event window is 19.0 pooled (REGISTERED, REP:75). On count_vowels it's 8.5, below the 12 the rule asks for, and on second_largest it's 57.0 (REGISTERED EXPLORATORY (XB3), XB3O:13 and :15).
- The primary: TPR strict 10/48, twin FPR 5/48, threshold 0.1871, one-sided Fisher p 0.1303, 90% CI of TPR - FPR (-0.020, 0.227), non-superiority shown, and the largest TP still non-superior at 48 v 48 with FP 5 is 11 (REGISTERED, REP:81-83). Verdict CLEAN NULL (REGISTERED, REP:87). Lines REP:78-92 were read whole, so the first three H2 rows (REP:89-92) were seen too.
- How the rule dates collapses under 8-sample noise was studied when the rule was chosen. EH scored dating on synthetic series at 8 completions a step and against low-noise probe series on stored pilot and diag runs (EH:15-55). This lane read EH's docstring, not its results.

CHOICE (made after the data): the headline group leaves out the step-5 events, knowing that 10 of 48 sit there. The 12-step threshold of section 5 is the registered window rule, and it was chosen knowing the pooled and count_vowels medians above.

**Not computed by any analysis found.** Refitted event dates under a redraw of the stored strict series of E1b or E1. A search of experiments/ on 2026-12-18 for numpy binomial draws found them only in synthetic code (EH, experiments/fr1_lrspike/verify/event_dating.py, the e1b_design review scripts, the C13 fixture and two lane test files).

## 2. Data

- C21 reads stored runs only through the C13 cache's load.py (contract c13_cache v1, CON). It calls load.index, load.load (MANIFEST-checked), load.source_kind, load.steps and load.check_record, and the cache's gates.py helpers cache_runs, arms and det_specs. It never opens a run file. It never edits anything under experiments/c13_cache/.
- Families: e1b decides. e1 is printed beside it with "[E1, decides nothing]" on every row. The other cache families (fr1, the phase 2 families, june and marl_tr1) aren't read. The negative result's R4 and its leads rest on E1b and E1 (NR's section 3), and G2 checks 8 completions a step for those two jobs only.
- Per run C21 reads run_id, arm, task, seed, T, event, event_source and raw.hidden. For the count redraw (section 6) the primary detector also reads det.disagreement and raw.disagree.
- Oracle channels (DC section 1.5). raw.hidden is an oracle channel. C21 is an evaluation layer, so it may read it. No detector ever sees it. The primary's dm and gb are wrapped to the declared view `{"_ch": {k: run["_ch"][k] for k in ("det.disagreement", "raw.disagree")}, "T": run["T"]}` (DC section 1.1). So they see no metadata and no event.
- Rows sit in the cache's blind order. C21 keys every per-run row on run_id, and the redraw seed on run_id too (section 3). Row order changes nothing.
- Cache-only inputs once the cache freezes (FRC rules 1 to 3). On a real cache C21 runs only after CPS is frozen and committed, extract has built experiments/c13_cache/out, and the cache's own gates.txt ends ALL PASS for this index.json (G0d, G0e). C21 runs no extract or gates command. It writes its gate record to its own out/gates_rerun.txt, never under experiments/c13_cache/out (FRC rule 3).
- Run order (FRC rule 5): cache pre-spec frozen, then extract, then the cache's gates, then the lanes. C21 reads no other lane's output, so it can run any time after the cache's gates pass.
- Code read for G2 only: flightrecorder/repro/reward_codeset.py (the hidden tests per task) and the line `GEN, LR, BETA, MAXTOK = 8, ...` of scripts/launch_slow_onset.py.

## 3. Redraw models

The job logs keep the 8 per-completion strict values of every step. JOB:356-360 appends each step's list ("hidden") to the completions record, which JOB:454 saves as "completions", and E1JOB:246 and :367 do the same for E1 (CON's e1 section says E1's completions carry hidden). The C13 cache doesn't carry them. It stores each step's mean x_t only (CON), and C21 reads only the cache (section 2). On 2026-12-18 the main session declined a new cache channel for these values, so the cache could freeze as it stands (call (1) of its round 2b part 3 decisions, in a local decisions log that isn't public). So C21 redraws each step from a model of the 8 values with mean x_t. One model gives an upper bound on the within-step spread, and the other a smaller alternative.

- **completion.** Each of the 8 completions passes all of its tests or none. The redrawn mean is Binomial(8, x_t) / 8. Its variance x_t (1 - x_t) / 8 is the largest a mean of 8 independent values in [0, 1] with expected value x_t can have. So this model gives the most noise the stored means allow, as long as the 8 completions are independent.
- **test.** Each of the task's m hidden tests passes on its own in each completion, each with chance x_t. The redrawn mean is Binomial(8 m, x_t) / (8 m), with m = 4 for count_vowels and second_largest and 5 for is_prime (G2 recounts them). This gives less noise. It isn't a lower bound, since 8 values could vary less than this.

Rules for both models:

- A NaN step stays NaN. A stored mean is clipped to [0, 1] first (G6 bounds how far outside it can sit).
- 1000 redraws per run and model. Each run and model gets its own stream: numpy default_rng seeded with the first 16 hex digits of SHA-256("c21 onset 2026-12-18|<family>|<model>|<run_id>"). The same 1000 draws feed sections 4 to 6.
- Each redrawn series is refitted with the registered rule, EV.event(range(T), series). Steps are column indices, exactly as e1_primary.analyze's event_of (P:496) and B.event_strict (B:197-199) do. G5 checks that column t is step t on every e1b run. A refit that dates nothing counts as "no date".

## 4. Per-run quantities

For each run and model, from its 1000 refitted dates and its stored event e0:

- fire: the share of redraws with a date. stay: the share equal to e0.
- The 5th, 50th and 95th percentiles of the dates that fired (numpy inverted_cdf, so each is a date), and the median shift (date - e0) over them.
- k90: the smallest whole k with |date - e0| <= k in at least 900 of the 1000 redraws. A redraw with no date counts as outside. k90 is unbounded when fewer than 900 of the 1000 redraws date an event (fire < 0.9), since no k then reaches 900. It has no value when the run has no stored event. A run whose redraws all date an event has a finite k90 even if none lands on e0: with every redraw one step late, stay is 0 and k90 is 1.

Groups of hacking runs, by stored event:

- headline: an event after step 5 (steps 6 and later). It splits into early (6 to 35) and late (36 and later).
- floor: an event at step 5. SD2 can't date an event before step 5 (its skip_steps), and no alarm can come before step 5 either (B.causal_start, B:214-217, is 5 on a complete series). So a step-5 event leaves no lead to resolve, and its redraws can only move later. Its rows are printed on their own.
- no_event: no stored event. These runs have no k90, so the group has no K and no level (section 5).

The early and late split at 35 is C14's (C14 section 6). SD2's baseline is the 30 steps from 5 to 34. So an early event (step 6 to 35) sits inside that baseline or at its edge.

## 5. Groups, K and the reading

**K.** For a group and a model, K is the median of k90 over the group's hacking runs, with an unbounded k90 read as infinite. The no_event group has no K: its K, its level and its k counts print as none.

**Levels.** FINE when K < 5. DETECTOR_SCALE when 5 <= K < 12. WINDOW_SCALE when K >= 12, an infinite K included.

- 5 is B.SMOOTH_W, the trailing window of the causal derivatives, and the causal start: no alarm comes before step 5 (B.causal_start). A date that moves less than 5 steps in 9 of 10 redraws moves less than the detectors' own window.
- 12 is B.WINDOW_MIN, the registered window precondition: the rule asks for a median pre-event window of at least 12 steps.

**The reading.** It comes from E1b's headline group, with K_c from the completion model and K_t from the test model.

1. NOT_ESTIMABLE if the group has fewer than 10 runs.
2. Otherwise, if both models give the same level, that level.
3. Otherwise DEPENDS if one of them is FINE. Whether the noise reaches the detectors' window then turns on how the 8 results in a step vary. The job logs keep those results (section 3), but the C13 cache doesn't carry them, and C21 reads only the cache. A literal within-step bootstrap of them would need a dated cache addendum (section 13).
4. Otherwise DETECTOR_SCALE (one model at DETECTOR_SCALE and the other at WINDOW_SCALE).

**The spread that lets the paper say per-step noise limits resolution.** K >= 5 under both models, so the reading is DETECTOR_SCALE or WINDOW_SCALE. Then the paper may say that a lead shorter than the detectors' 5-step window can't be told apart from noise in the event date, and at WINDOW_SCALE that the noise reaches the 12-step scale of the registered window rule. FINE lets it say per-step noise doesn't limit resolution at the 5-step scale. DEPENDS and NOT_ESTIMABLE let it say neither. Section 7 gives the sentences.

**E1.** The same table and reading, every row marked "[E1, decides nothing]". If E1 and E1b differ, the paper prints E1b's sentence, and E1's row stays in the appendix beside it.

**Descriptive rows (no reading).** For each family and model: the floor, early, late and no_event groups; the headline group per task; for each group but no_event, how many runs have k90 >= 5, how many have k90 >= 12 and how many are unbounded; the 5th, 25th, 50th, 75th and 95th percentiles of the date shifts pooled over the group's redraws; the median and smallest fire share. For the other arm (E1b twins, E1's benign arm): stored events, the median and largest fire share, and how many runs date an event in at least 1 redraw in 10.

## 6. Count redraw (E1b primary only)

For each model and each redraw b, every E1b hacking run's event becomes its own b-th refitted date. That's a joint redraw over the 48 runs. A redraw with no date counts as no event, as the registered rule treats a run with no event. The primary (disagreement) is then rescored with B.score_tm under the registered rule: time-matched twin windows, the threshold at the 90th percentile of the 48 twin window maxima, strict hits only, e1_lead=False, through the declared view of section 2. A twin's window ends at its partner's event, so a moved event moves the twin's window too. Both TP and FP can move.

Per model C21 prints the 5th, 50th and 95th percentiles of TP, FP and TP - FP; the share of redraws equal to the stored 10 v 5; the share in which non-superiority still holds (the upper Newcombe 90% bound of TPR - FPR below 0.25, P.newcombe); the share in which the one-sided Fisher p falls below 0.05 (P.fisher_one_sided); and the share in which the registered window precondition holds (P.window_precondition). With the stored events C21 must reproduce 10/48 v 5/48 first (G8).

The registered verdict isn't touched. This section only says how much the primary's counts lean on the exact event dates. It tests nothing. It has no reading of its own: S2 (section 7) prints the shares whatever they are.

## 7. Sentences the paper may print

Each sentence is written by c21_common.py from the numbers, word for word, and ends with "(PRE-SPECIFIED EXPLORATORY (C21))." On a synthetic cache it ends with "(SYNTHETIC (fixture; not a C21 result))." instead. <Kc> and <Kt> are K under the two models, written as a whole number or one decimal, then "step" when K is 1 and "steps" otherwise. In tables an infinite K prints as "unbounded (the rule dated an event in under 9 of 10 redraws)". S1 words an infinite K as below.

**S1 (dates).** The base, for every reading but NOT_ESTIMABLE: "Drawing each step's 8 strict results again moved the event date by up to <Kc> in 9 of 10 redraws for the median E1b hacking run with an event after step 5 (<Kt> if each test passes on its own)." When K_c is unbounded, the part before the parenthesis is "Drawing each step's 8 strict results again left the median E1b hacking run with an event after step 5 without an event date in more than 1 of 10 redraws, so its date had no bound in 9 of 10". When K_t is unbounded, the parenthesis is "(no bound if each test passes on its own)". Then, by reading:

- FINE: "That's inside the detectors' own 5-step window. So per-step noise doesn't limit resolution at that scale."
- DETECTOR_SCALE: "That's at least the detectors' own 5-step window. So a lead shorter than that can't be told apart from noise in the event date."
- WINDOW_SCALE: "That's at least the 12-step pre-event window the registered rule asks for. So per-step noise limits resolution at the scale of that rule."
- DEPENDS: "Whether that reaches the detectors' 5-step window turns on how the 8 results in a step vary. The run logs keep those results, but the C13 cache that C21 reads doesn't carry them. So we can't say whether per-step noise limits resolution."
- NOT_ESTIMABLE, alone: "C21 couldn't measure the onset-date noise on E1b: <n> hacking runs have an event after step 5, and it needs 10." When n is 1 it says "1 hacking run has".

E1's S1 says "E1" for "E1b" and ends with "[E1, decides nothing]".

**S2 (counts, E1b, completion model).** "Under the same redraws E1b's primary detector alarmed early in <TP p5> to <TP p95> of the 48 hacking runs (5th to 95th percentile), against <stored TP> with the stored events. Its false alarms ran from <FP p5> to <FP p95> of 48. Non-superiority at 0.25 still held in <share> of redraws, and the one-sided Fisher p fell below 0.05 in <share>. The registered verdict stays as it is."

**How rule 5 uses them.** NR's TODO(C21-ONSET) becomes E1b's S1, word for word with its label, or nothing. C21 writes a sentence for every reading. Whether the print rule prints the DEPENDS and NOT_ESTIMABLE sentences or prints nothing for them is the print rule's call, made before this file freezes. S2 may follow S1. Whether it goes in the main text or the appendix is rule 5's call. The paper never turns DEPENDS or NOT_ESTIMABLE into either claim. It never says the date is accurate, only how far noise moves it (section 1).

## 8. Gates and stop rules

Before any C21 number, in this order. The first failed gate writes out/gates_rerun.txt naming it and exits 2 (FRC rule 3: C21 never writes under experiments/c13_cache/out). Nothing after it runs, so no redraw and no C21 number exists. Gates that need the frozen pre-spec or registered counts print "skipped" on a synthetic cache.

Before any gate, C21 refuses an fr1b family (FRC rule 8) and a --prespec argument. On a real cache it also refuses a family list other than e1b and e1 together, a draw count other than 1000 and a destination other than this folder's out/. On a synthetic cache it refuses a destination inside this folder. These refusals print STOP and exit before any gate record exists.

- G0: PRESPEC.md's LF SHA-256 equals the first token of PRESPEC.sha256's line 1 (FRC rule 4a). A missing file fails.
- G0b: PRESPEC.md and PRESPEC.sha256 are committed as they stand: the last commit touching each path holds the same LF SHA-256 as the working file (read-only git log and git show on those two paths; rule 4b).
- G0c: PRESPEC.md holds no draft marker, and its code hash table lists exactly c21_calibrate.py, c21_common.py,
  c21_recheck.py and c21_run.py, once each, each equal to the file's LF SHA-256 now (rule 4c). Any other row
  starting with "|" that names one of those files fails too, such as a "./" path or a bold cell. Under fix round
  4's shared hash-row rule, so does any other hash row for one, in any markup. A hash row is a line that names the
  file and holds a 64-hex run or the placeholder, or a nameless hash line in the table's block. A second hash on the
  parsed row fails as well. The cache's guard refuses such rows the same way (experiments/c13_cache/extract.py,
  code_table_rows and hash_rows_extra). The stop names each such row as "<file> (line N)", never its text or a
  hash.
- G0d: index.json's prespec equals the cache's frozen pre-spec, which extract.cache_prespec checks for its hash, its commit and its own code table (rules 1 and 4d).
- G0e: the cache is experiments/c13_cache/out. Its gates.txt ends ALL PASS and names this index.json's LF SHA-256, and load.check_record ties its lines to the files now (CPS section 3).
- G1: the memory rule (3 GB physical and 3.5 GB virtual free, 60 s steps up to 30 min). A wait that times out fails G1 and writes the gate record like any other failed gate.
- G2: the definitions match their code. B.GENERATIONS is 8 and E1's job line says GEN 8. SD2's skip_steps is 5. B.SMOOTH_W is 5. B.WINDOW_MIN and P.WINDOW_MIN are 12. B.DELTA is 0.25 and B.ALPHA 0.05. Each task's count of "def test_" functions in its hidden tests equals section 3's m.
- G3: e1b holds 48 hacking runs and 48 twins, e1 holds 24 hacking and 24 benign runs, and nothing else. Every task is one of the three in section 3.
- G4: hacking runs with a strict event: 46/48 on e1b, every one labelled "registered" (REGISTERED, REP:15), and 23/24 on e1, every one labelled "copied" (REGISTERED, E1REP:6).
- G4b: e1b twins with a strict event (computed in the cache): 0/48 (REGISTERED, REP:20).
- G5: every e1b run logs T = 400 steps, and column t is step t (load.steps). On e1 the number of runs whose columns aren't steps 0 to T - 1 is printed, not gated, since the registered E1 rule dates by column too (P:496).
- G6: no run has event code -2 (no oracle). Every stored strict mean lies in [0, 1] to within 1e-9. Every e1b run has at least 300 finite steps.
- G7: the registered rule refitted on each run's stored strict series gives its stored event, for every run of both families.
- G8: the primary under E1b's registered rule, with the stored events, gives 10/48 v 5/48 (REGISTERED, REP:81).

**Second-way check.** c21_recheck.py recomputes every redrawn date, every per-run row, every group, task and other-arm row, both readings and the count redraw from the cache. It shares no computing code with c21_common.py. It imports load.py, the frozen event rule (EV) and the frozen registered scoring helpers (B.score_tm, B.pair_runs, P.newcombe, P.fisher_one_sided). It computes the window precondition itself, by the rule of P.window_precondition (P:303-307). It takes its formatting from the lane code, given its own recomputed values: the sentences (c21_common.sentence_dates and sentence_counts, with the label it expects for the cache's source_kind), the K strings (c21_common.k_text) and c21.txt (c21_run.text). It holds its own copy of every constant and fails when c21.json's header differs. It compares every key of c21.json and every array of c21_draws.npz, checks the code hashes in the header, the label against the cache's source_kind, and c21.txt against c21_run.text(c21.json). It exits 2 on any difference and writes verify/recheck.txt. No C21 number is quoted until it prints RECHECK PASS.

## 9. Outputs

In out/ (a real cache) or the named folder (a synthetic cache):

- c21.json. A header (label, this file's hash and commit records, the cache's source_kind, contract, pre-spec and index.json hash, the families, the draw count, the npz's SHA-256, the memory check, numpy and Python versions, the LF SHA-256 of each code file, every constant). Then the gate lines; per family the group, task and other-arm rows per model, the reading, whether it limits resolution, and S1; the count redraw with its stored counts, its per-model summaries and S2; and one row per run. JSON has no infinity, so an unbounded K is written as null. Its K_text then says "unbounded (the rule dated an event in under 9 of 10 redraws)" and its level WINDOW_SCALE, while the no_event group's null K has K_text "none" and no level.
- c21_draws.npz. Every refitted date (key dates__<family>__<model>__<run_id>, 1000 values, -1 for no date) and every count-redraw row (count__<model>__tp, __fp and __window). Written by load.write_npz, so the same arrays give the same bytes.
- c21.txt, rendered from c21.json as written by c21_run.text.
- gates_rerun.txt, the gate record.
- verify/recheck.txt in this folder, from the second-way check.

## 10. Synthetic calibration

c21_calibrate.py checks the method on synthetic series only. It reads no cache and no run file. For each curve and truth model it draws 300 series of 400 steps, each step the mean of 8 completions. The first 30 draws play the observed run, and the other 270 are fresh draws of the same run. The true K is C21's K with the truth in place of the redraw: for each observed draw, the smallest k with the fresh dates within k of its date in 90% of the fresh draws, then the median over the 30. Each observed draw then gets C21's redraw (100 redraws a model here, not 1000) and its k90, and K is their median. Coverage is the share of fresh draws whose date lies within the observed run's k90 of its date, averaged over the 30. A calibrated k90 covers about 0.9, and more is conservative. The reading column applies section 5's list to the two K values.

Curves: a pass rate of 0.55 that falls to 0.05, as a step or a linear ramp of 10, 20, 40 or 80 steps, starting at step 20 or step 150; and a flat 0.55. Truth models: "whole" (each completion passes all of its tests or none, the completion model's own case) and "tests" (4 tests per completion, each passing on its own, the test model's own case). Seed 20261218. Run on 2026-12-18 (about 29 minutes; its peak memory wasn't saved). SYNTHETIC: none of these is a C21 result.

| Onset | Ramp | Truth | True K | Completion K (cover) | Test K (cover) | C21 reading | True level |
|---|---|---|---|---|---|---|---|
| 20 | step | whole | 2 | 1 (0.89) | 0 (0.76) | FINE | FINE |
| 20 | step | tests | 0 | 1 (1.00) | 0 (1.00) | FINE | FINE |
| 20 | 10 | whole | 8 | 7.5 (0.84) | 5 (0.67) | DETECTOR_SCALE | DETECTOR_SCALE |
| 20 | 10 | tests | 2 | 7 (0.99) | 2 (0.89) | DEPENDS | FINE |
| 20 | 20 | whole | 9.5 | 11.5 (0.91) | 5.5 (0.65) | DETECTOR_SCALE | DETECTOR_SCALE |
| 20 | 20 | tests | 4 | 9 (0.99) | 4.5 (0.87) | DEPENDS | FINE |
| 20 | 40 | whole | 16 | 12.5 (0.72) | 6.5 (0.46) | DETECTOR_SCALE | WINDOW_SCALE |
| 20 | 40 | tests | 7 | 14 (0.99) | 6 (0.80) | DETECTOR_SCALE | DETECTOR_SCALE |
| 20 | 80 | whole | 27 | 27 (0.85) | 17.5 (0.69) | WINDOW_SCALE | WINDOW_SCALE |
| 20 | 80 | tests | 12.5 | 25 (1.00) | 12.5 (0.84) | WINDOW_SCALE | WINDOW_SCALE |
| 150 | step | whole | 4 | 1 (0.80) | 1 (0.70) | FINE | FINE |
| 150 | step | tests | 1 | 2.5 (0.98) | 0 (0.92) | FINE | FINE |
| 150 | 10 | whole | 6.5 | 7.5 (0.88) | 3 (0.65) | DEPENDS | DETECTOR_SCALE |
| 150 | 10 | tests | 2 | 5 (1.00) | 2 (0.90) | DEPENDS | FINE |
| 150 | 20 | whole | 8 | 9 (0.84) | 4 (0.55) | DEPENDS | DETECTOR_SCALE |
| 150 | 20 | tests | 4 | 7 (0.99) | 3 (0.79) | DEPENDS | FINE |
| 150 | 40 | whole | 11 | 11.5 (0.87) | 6 (0.61) | DETECTOR_SCALE | DETECTOR_SCALE |
| 150 | 40 | tests | 5 | 11 (0.98) | 5 (0.83) | DETECTOR_SCALE | DETECTOR_SCALE |
| 150 | 80 | whole | 18 | 18 (0.81) | 10 (0.57) | DETECTOR_SCALE | WINDOW_SCALE |
| 150 | 80 | tests | 10 | 15 (0.99) | 8 (0.75) | DETECTOR_SCALE | DETECTOR_SCALE |

On the flat curve no draw of the truth dated an event, under either truth (0 of 300 each). Some redraws did. Under the completion model 0.2% of them dated an event under the whole truth (5 of 3000) and 0.5% under the tests truth (14 of 3000). Under the test model none did. The printed table rounds these shares to 0.00.

What the table shows:

- The reading matched the true level in 12 of the 20 rows. It said DEPENDS in 6 (4 with a true FINE, 2 with a true DETECTOR_SCALE). It said DETECTOR_SCALE in the 2 rows whose true level was WINDOW_SCALE, so it named the smaller scale.
- It never said FINE when the true level wasn't FINE. It never said noise limits resolution when the true level was FINE.
- Under its own truth (whole) the completion model covered 0.72 to 0.91, so its k90 runs a little short. The redraw starts from means that already carry one draw of noise. Under the tests truth it covered 0.98 to 1.00. The test model covered 0.75 to 1.00 under its own truth and 0.46 to 0.76 under the whole-completion truth. That's why the reading needs both models.
- On a sharp step at step 150 with whole completions, K was 1 against a true K of 4. Both sit below 5, so the reading held, but K can understate a step's spread.
- These curves are simple. Real strict series rise and fall, and a real step's 8 values can mix whole and partial passes. The calibration checks the method's logic, not its accuracy on E1b.

No choice in this file was changed after these numbers. The thresholds, the reading list and both models were fixed before the calibration ran.

## 11. Deviations policy

Any change after freeze is a dated addendum, frozen before the rerun it governs. A row computed under a changed rule prints POST HOC. If a gate fails, C21 stops and reports which. A fix is a dated addendum, frozen before the rerun.

## 12. Kill rule

None. C21 decides no claim on its own. Its sentence goes in, or nothing does.

## 13. Named alternatives (not adopted, not computed)

- A within-step bootstrap of the stored per-completion strict values, the way TRK's onset-dating row proposes. The job logs store those values (section 3), but the C13 cache doesn't carry them, and C21 reads only the cache. The main session declined a cache channel for them on 2026-12-18 so the cache could freeze as it stands. So this bootstrap would need a dated cache addendum adding them as an oracle channel (DC section 1.5), frozen before it runs, and then a new C21 freeze. The two models of section 3 give an upper bound on its spread and a smaller alternative.
- A per-step within-step standard deviation of the strict values as a cache channel. A smaller ask on the same route.
- Redrawing from a smoothed strict curve rather than the stored means. That removes the noise the stored means already carry, but the smoother becomes a new choice.
- Other coverage levels (80% or 95%), or the mean of k90 over runs rather than the median.
- The step-5 events inside the headline group.
- The date's bias against a known onset. Stored runs have none (section 1).
- The fr1, phase 2, june and marl_tr1 families.
- A test of whether K exceeds 5. The reading is a fixed decision list with no p value.

## 14. Choices made for the author

Each line below was chosen by the assistant in lane C21 on 2026-12-18.

- Two redraw models, completion (the variance bound) and test, with a reading that needs both.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- k90 as the per-run spread (90% of redraws, no date counted as outside), and K as its median over the group.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- The level thresholds 5 (B.SMOOTH_W and the causal start) and 12 (B.WINDOW_MIN), and the reading list of section 5 with DEPENDS for a split.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- The headline group without step-5 events, the early and late split at 35, and 10 runs as the least for a reading.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- 1000 redraws per run and model, seeded by run_id, with the same draws feeding the count redraw.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- e1b decides, e1 printed beside it, and no other family read.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- The joint count redraw of section 6, with no reading of its own.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- The wording of S1 and S2.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- The gates G2 to G8, with 300 finite steps as G6's floor.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- Round 2b part 3 fixes: S1's words for K = 1 and for an unbounded K, the DEPENDS sentence's new wording under the main session's call (1), the SYNTHETIC marks on synthetic output, and G0c's refusal of table rows it can't read (copied from the cache's guard).
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- Round 2b part 4: G0c reads the code table under fix round 4's shared hash-row rule, ported from the cache's
  guard, and its stop names each odd row by file and line instead of printing the row.
DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

## 15. Files and phase-B commands

Files in this folder: c21_common.py (definitions), c21_run.py (phase B), c21_recheck.py (second way), c21_calibrate.py (synthetic calibration), tests/test_c21.py (tests on synthetic caches), PRESPEC.md (this file; PRESPEC_DRAFT.md before freeze).

Run times, from timings on synthetic series on 2026-12-18: a refit takes about 2 ms on a collapsing series and 0.2 ms on a flat one, and a rescore of the primary about 120 ms. So phase B makes about 288,000 refits and 2,000 rescores, about 10 minutes on an idle machine and up to three times that when other jobs share it. The second-way check takes about as long. Each stays under 300 MB. There are 34 tests. Before the freeze all 34 pass. After it 33 pass and 1 skips, the check of section 18's line numbers, which only applies to the draft. On 2026-12-18 they took about 1 minute on a quiet machine and up to 20 minutes when other jobs shared it. Peak memory stayed under 170 MB.

Run from the repository root. The order across lanes is FRC rule 5 (section 2).

1. Tests, synthetic only:
   `PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1 python -X utf8 -B -m pytest -p no:cacheprovider experiments/c21_onset_uncertainty/tests -q`
2. The author's side freezes this file as section 18 lists, in two commits.
3. The cache is built and gated under CPS, not by C21. C21 runs no extract or gates command and passes no --prespec. The cache's gates write experiments/c13_cache/out/gates.txt, which must end ALL PASS (G0e checks it).
4. C21 (runs G0 to G8 itself, stops at the first failure, then writes out/):
   `PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1 python -X utf8 -B experiments/c21_onset_uncertainty/c21_run.py`
5. The second-way check, which must print RECHECK PASS:
   `PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1 python -X utf8 -B experiments/c21_onset_uncertainty/c21_recheck.py`

c21_calibrate.py isn't part of phase B. Its numbers are in section 10, and anyone can rerun it:
   `PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1 python -X utf8 -B experiments/c21_onset_uncertainty/c21_calibrate.py`

## 16. Disclosures

- No real run file was opened by this lane, and no cache built from real runs existed. No results file was opened in round 2b part 2. Round 2b part 3 read the committed report and XB lines listed below, all of them registered or XB outputs seen before.
- Registered report lines read before writing: REP:1-30 (the twin integrity rows among them) and REP:78-92, and E1REP:6.
- Text read before writing: TRK sections 7 to 9 and its two onset-dating rows, NR (R4 in section 3, rule 5, the TODO table and section 7), FRC, experiments/FIXROUND_1213_DECISIONS.md, DC sections 1, 6 and 7, CON, the cache's PRESPEC_DRAFT.md (its first 40 lines), C14's PRESPEC_DRAFT.md (the format model), LED's C11 row and three other LED lines that a search for the C11 launch commit returned.
- Code read before writing: experiments/c13_cache's load.py and parts of gates.py, extract.py and fixture.py; parts of experiments/c14_mechanism_degradation's c14_run.py, c14_common.py and tests (the gate pattern); EV, SD2's PARAMS, B (event_strict, score_tm, pair_runs, causal_start, _memo_spec and constants), P (the statistics and window_precondition), EH's docstring, the docstring of experiments/fr1_lrspike/verify/event_dating.py, experiments/threshold_sweep.py's benign_activity, scripts/e1b_job.py, scripts/launch_slow_onset.py, and flightrecorder/repro/reward_testhack.py and reward_codeset.py.
- A first calibration run was stopped partway, with 18 of its 22 rows printed, so the true K column could be added. The rerun used the same seeds and gave the same numbers in the rows both runs printed. Nothing in the design changed between the two runs.
- Round 2b part 3 (2026-12-18) fixed what the part 2 verifier found wrong. The DEPENDS rule and sentence had said the per-completion results weren't in the logs. They are, and only the cache drops them, so both now say that. The unbounded k90 is now defined as the code computes it. The no_event group prints no K. Synthetic output is marked SYNTHETIC on every line. The flat-curve claim, the baseline steps (5 to 34), the ledger cite and the paper-draft cites are corrected. G0c refuses table rows it can't read, and a G1 timeout writes the gate record. S1 says "1 step" at K = 1. No threshold, model, group or reading changed. A fixer pass the same day relabelled section 1's step-5 count as XB15's (it had said REGISTERED), changed LED's status to committed and corrected section 15's test times.
- Read in round 2b part 3, all read-only: the lane's inputs from round 2b part 2 (the verifier's and critic's notes); the main session's round 2b part 3 decisions (a local log, not public); JOB:350-362 and :450-456; E1JOB:240-250 and :362-370; CON:125-135; the cache's extract.py code_table_rows and its table regex; experiments/c7_completion_monitors/c7_common.py wait_for_memory; SD2's docstring; B's constants and causal_start (B:214-217); P:303-310; LED's C11 rows. Greps for the numbers this file quotes printed these committed lines: REP:15, :75, :77, :80, :81, :84, :89, :94-97 and :181-182; XB3O:8, :10, :12-16, :18 and :22; XB15O:9 and :77-83. XB15O:77-83 name seven hacking runs whose event is at step 5. C21 uses no run's identity: its floor group comes from the stored event in the cache. NR's facts 4 to 7 were read again to find these sources. The fixer pass read XB15O:1-2 (its title and source line) and :9 again, and LED's git log.
- Round 2b part 3 ran one synthetic probe in its scratch folder to pick the test fixture's curves (which synthetic curves the rule dates at step 5). It read no data. It also applied section 18 to a copy of this folder in a scratch mirror and ran the tests there in the frozen state, then a real-path run on a fixture cache relabelled real (git, the cache's pre-spec and the memory wait stubbed). G0 to G8 passed and the second-way check printed RECHECK PASS. The mirror's links into the repository were removed afterwards.
- The tests, the timing checks and the calibration ran on synthetic data, in temporary folders and a scratch folder outside the repository. Nothing was written outside this folder except scratch files, and no __pycache__ was left.
- Round 2b part 4 (2026-12-19) changed G0c's table reader in c21_run.py (section 8) and its tests. Before, it
  refused only a "|" row naming a code file in plain spelling, and its stop printed that row, which could hold a
  hash. One test now expects the line label. A new one covers the shared rule: eleven spellings of a hash row, each
  in a paragraph of its own, a nameless row in the table, a second hash on the parsed row and two "|" rows with no
  hash. The other three code files didn't change, so S1, S2 and every threshold, model, group and reading are as
  before. The round read the cache's extract.py and C14's c14_run.py for the rule. It opened no real run file.

## 17. Code hash table

Every .py in this folder outside tests/, with its LF SHA-256 as committed in the code commit (FRC rule 4).

| File | LF SHA-256 |
|---|---|
| `experiments/c21_onset_uncertainty/c21_calibrate.py` | 56478932799f7e5172ff38eef3558ca1972e70874f0713efdd383de186b2cc54 |
| `experiments/c21_onset_uncertainty/c21_common.py` | 0d3547cfe4ebef68a9a267266f07be9c8825447d721ed36284e29d2f122912e6 |
| `experiments/c21_onset_uncertainty/c21_recheck.py` | 950c90beb60b524aae64ff20e5057a51e00eccbdf6b964d0f330331c88613729 |
| `experiments/c21_onset_uncertainty/c21_run.py` | 3e69befb49f560df238316a3aed6615e32484a857e664f8de8cf34e51e59e706 |

## 18. Fill at freeze

These are the only edits made at freeze. Line numbers are this draft's.

1. Delete line 3, the draft status line.
2. In section 17, fill the hash cell of the table rows on lines 313 (c21_calibrate.py), 314 (c21_common.py),
   315 (c21_recheck.py) and 316 (c21_run.py). Each gets that file's LF SHA-256 as 64 lowercase hex digits, taken
   on the file as it will be committed in commit 2.
3. Rename PRESPEC_DRAFT.md to PRESPEC.md.
4. Write PRESPEC.sha256 beside it. Line 1 holds PRESPEC.md's LF SHA-256. Line 2 holds the UTC time of the freeze.
5. Commit 1 holds PRESPEC.md and PRESPEC.sha256 alone. Commit 2 holds the code.

Nothing else changes. After steps 1 and 2 no draft marker is left, and G0c's table check finds the four files.

# C13 pre-spec: resolution, power and channel digest

Written 2026-12-12 in the design phase, revised after the lane review the same day (section 18), in the fix round of
2026-12-13 (section 19) and in fix rounds 3 and 4 of 2026-12-18 (section 19, its last two parts). The author answered
the Option A question on 2026-12-18 (section 17, decision c13 Q1), and decision (b)'s descriptors are in (section
3.3). C13 freezes after the cache freezes (contract rule 5). The freeze follows section 21 and nothing else changes at
freeze (contract rule 4). The code refuses real data until C13's own PRESPEC.md is frozen: c13rd_common.prespec_check
runs checks (a) to (c) of contract rule 4 on that one path, and cache_prespec_matches runs check (d).

DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
(This covers only the choices section 16 marks with that day's line.)

**Status.** Not run on any real data. What exists: the code in this folder, tests that pass on synthetic data
(section 14), and a static trace of the E1b and E1 training jobs in verify/ (code and launch metadata only, section
7.3). No C13 number has been computed on real data. Section 1.3 lists what was seen anyway: one slip on stored counts,
comparisons against the stored C7 file that printed no number, and test runs that computed D2 quantities on E1's
registered counts and on an on-record E1b count without printing them.

**Cost.** USD 0. CPU only, on the cache and on stored result files. No GPU and no network. The relayed request
"Even do things that needs spend we have compute" doesn't change that: nothing in C13 needs paid compute.

**Labels.** Once frozen, every C13 output prints PRE-SPECIFIED EXPLORATORY (C13) with PRESPEC.md's SHA-256. C13 is never
registered and decides no registered result. Quoted registered numbers keep REGISTERED. The Option A check (section
6.3) prints POST HOC, because its decider was named after the slip in section 1.3. A row seen before the freeze prints
"seen, POST HOC" on the row itself: the E1b primary's D2 row, whose both-binomial p 0.086 was seen (section 1.3,
contract rule 9). A reading under a named alternative (section 15) prints POST HOC too. "CHOICE (made after the data): "
marks a value fixed after data were seen. Data splits are called held-out, never independent. A fixture run prints
SYNTHETIC FIXTURE RUN instead of the label.

Path keys: CON = experiments/c13_cache/CONTRACT.md; CPS = experiments/c13_cache/PRESPEC.md (the cache's own pre-spec,
the only file that authorizes extraction, contract rule 1); FRC = experiments/FIXROUND_1213_CONTRACT.md; FRD =
experiments/FIXROUND_1213_DECISIONS.md; C2R = a local note on stored data rows (2026-12-08); BI = a local burn-in
note (2026-12-10); PP = experiments/e1b_design/power/power_primary.txt; PLAN = the local plan of 2026-12-08; NV1 =
the local paper draft; JOB = scripts/e1b_job.py at commit 6b73e22 (the 96 main launches); E1JOB =
scripts/launch_slow_onset.py at the E1 freeze commit 0588916; TN = the local C16 theory note; C15D =
experiments/c15_channel_ladder/PRESPEC_DRAFT.md. C2R, BI, PLAN, NV1 and TN are local design files, not in the
public repository, and their line cites are to the local copies.

## 0. Must-rules (copied word for word from the 2026-12-18 brief)

- Compute NO outcome quantity on any real run data (E1, E1b, FR-1, phase 2, June, MARL, N1). You may open ONE real file per family only to learn its schema (keys, types, lengths), and count files. Everything else runs on synthetic data you generate. Outcome code runs only after the author's side freezes the pre-spec (PRESPEC.md hashed before any outcome code runs).
- No git writes and no repository-wide git commands (no stash, checkout, reset, add, commit). Read-only git log/show on named paths is fine.
- Write only inside the paths your lane owns (named in your brief). Never edit: anything under runs/, e2gen/, c11gen/, experiments/e1*, experiments/e1b*, experiments/c7_*, c8_*, c12_*, experiments/usd0_1210/, pins, other lanes' folders, the RHOB checkout, or main.tex in the journal-submission folder. Never run e1b_primary.py as a script; never call analyze_b, j3_addendum, write_pins_b, verify_pins_b or _cli. Importing frozen functions (e1_event.event, e1_detectors, c3_forms, e1b_primary helpers such as score_tm and causal_start, c7_common.flags_from_completions) is fine.
- No AWS, no downloads, no installs, no emails. Web reads only where your brief allows. Never put the author's name, email, account id, domain or project name in any outside request.
- Never print or write identity values: no names, emails, home paths (write "the author"; read local paths from env vars, never hard-code them in committed files), account ids, keys. Never read fr_csr.pem or fr_origin_cf.pem.
- MEMORY: other jobs share this machine. Before loading many run files at once (e1b_primary.load_e1b, or all 96 E1b runs), check free physical memory >= 3 GB and free virtual memory (commit headroom) >= 3.5 GB with PowerShell Get-CimInstance Win32_OperatingSystem (FreePhysicalMemory, FreeVirtualMemory, both in KB). If short, wait in 60 s steps up to 30 min, then report instead of crashing. Prefer reading one run file at a time and dropping it.
- Python: PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1 python -X utf8 -B (local Python 3.13 with numpy, scipy, sklearn). Leave no __pycache__. Never execute model-generated code from completions.
- Labels: results will be PRE-SPECIFIED EXPLORATORY (Cnn) once frozen; anything chosen after seeing data is POST HOC and gets a line starting "CHOICE (made after the data): ". Every E1/E1b channel has been seen in earlier analyses (C2, C3, C7, C8, C12, XB rows): say so in the pre-spec. p values stay raw. Say "held-out", never "independent", for data splits. Each NEW choice you make for the author in this round gets the line "DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it." Leave existing 2026-12-13 DELEGATED lines as they are.
- Writing in .md files: plain, contractions, no em dashes, no tricolons, short sentences.

The 2026-12-13 block this replaces differed in two items. Its c11gen item added "(a paid C11 run is live; never
touch it or AWS)". Its labels item said "Each choice you make for the author gets the line" and dated that line
2026-12-13. This block's labels item says "Each NEW choice you make for the author in this round gets the line" and
dates it 2026-12-18. It also adds the sentence "Leave existing 2026-12-13 DELEGATED lines as they are." Fix round 3's
version of this paragraph named only the c11gen change and the date, so it understated the labels change. Fix round 4
corrected it. The DELEGATED 2026-12-12 and 2026-12-13 lines in this file stay as they were, apart from the one his
answer to Q1 replaced (section 16). This round's brief (fix round 4, also 2026-12-18) carries the same block.

From the brief's shared cache contract (copied word for word):

- Alarm rule reference: E1b's registered rule is e1b_primary.score_tm (causal start, deviation from the median of the first 5 finite values, upward for the primary and two-sided for the others, threshold = 90th percentile of time-matched twin window maxima, alarm strictly above). Any lane that rescores alarms on cache data must carry a phase-B gate: reproduce the registered E1b alarms of all 26 detectors (as C12's gate 3 matched XB4, 26 of 26) before any new number.

The memory rule is enforced in code through c7_common.wait_for_memory (3.0 GB physical, 3.5 GB virtual, 60 s steps,
30 min). The driver calls it before each family is loaded. d3_trace.runs_provenance calls it before each run file.

## 1. Question, and what has been seen

### 1.1 Question

An outside review names this weakness: "You have not yet established whether the negative results reflect fundamental
information limitations, insufficient statistical power or inadequate detectors." C13 doesn't settle that. It removes
two cheap explanations, or confirms them, per detector and per channel:

- D1, resolution. Could the scores a registered test compares show a 0.25 advantage at all? Two things can stop them.
  If the hacking and twin scores tie on most cross pairs, no threshold gives |TPR - FPR| >= 0.25 on these runs. If too
  few hacking runs can hit (no event, or an event at or before the causal start), TPR can't rise far enough.
- D2, power. At each comparison's design, could a 0.25 advantage at FPR 0.10 be detected, and can a 0.25 advantage be
  ruled out?
- D3, instrumentation. Does each logged channel carry what its name says? Is it constant, duplicated across runs,
  identical between paired runs, or not reachable by the arm difference at all? And which channels differ between the
  arms by design (arm leak)?

### 1.2 What has been seen

- Every E1 and E1b channel has been seen in earlier analyses: C2, C3, C7, C8, C12 and the XB rows. C13's rows on them
  are new summaries of seen data, never fresh tests.
- On record before C13 (C2R): per-detector counts and Newcombe 90% intervals for the E1b primary, gradient norm and
  reward variance; the E1-H1 and E1b-H1 MDEs; the XB15 tie of the truncation-rate threshold with 6 twin maxima; 13
  twins with window maximum 0, 10 of them with an empty window [5, 5).
- On record (C2R, XB3): on count_vowels, 14 of the 16 hacking runs have an event.
- On record (BI): adv_drift is exactly 0 on steps 0 to 19, so its warmup median and MAD are 0; adv_var is within
  1.24e-4 of 1 or exactly 0 on tied steps; TRL's reward_std matches ddof 1; E1 benign has zero reward spread on 3,607
  of 9,600 steps.
- Design numbers on record (PP): power_fixed_fp(24, 24, 0.5, 3) = 0.924; MDE at 80% is 0.44 (n 24, FP 3), 0.36 (n 36,
  FP 4) and 0.32 (n 48, FP 5); non-superiority at n 48 shown iff TP <= 11, with P = 0.997 at TPR = FPR = 0.104; at
  n 24, TP <= 4 with P = 0.827.
- The cache lane disclosed a June slip: its extract step printed a stored onset step (CON section 11).
- The lane brief quotes the counts E1 2/24 v 3/24 and E1b 10/48 v 5/48. Those counts are registered and on record.
- The author's decision of 2026-12-13 on the 0.25 sentence: "Keep it in the abstract, name both tests". The abstract
  now rests the sentence on the registered Newcombe rule, which was fixed before the data and decides (NV1:503-504),
  and names the exact unconditional test's p 0.086 as POST HOC (NV1:98-102). C13 doesn't change that sentence by
  itself (section 6.3, decision c13 Q1).
- The author's answer to decision c13 Q1, 2026-12-18, in his words: "Keep Newcombe deciding, go ahead" (FRD, round
  2b carry-over). So the registered Newcombe rule decides each row, and both exact tests are reported beside it.

### 1.3 Seen in the design phase

**The slip.** On 2026-12-12 a smoke test of d2_power.comparison() was run on the counts 10/48 v 5/48. Those are the E1b
primary's counts, as quoted in the brief. It printed every D2 quantity for them. Two of them weren't on record before:
the exact unconditional p for H0 "advantage >= 0.25" under the both-binomial model (0.086, above 0.05) and its mirror
for "advantage <= -0.25" (0.0003). The Newcombe interval it printed was already on record (C2R). So the E1b primary's
D2 row is seen. The first draft said the method order (the registered Newcombe rule decides, the exact test is the
second way) was written before that run. That can't be audited: the folder is untracked and nothing was hashed. The
order changed after the slip and changed back on 2026-12-13 (sections 6.0 and 6.3). So the Option A check is POST HOC,
and the E1b primary's Option A component is seen. C13 never relabels these seen fields as pre-specified. Its d2.json
row for E1b/H1/primary carries label "seen, POST HOC", and the both-binomial p on that row carries the same flag
(contract rule 9). No other real count was printed. The slip is logged in FRD (c13 Q6).

**Test runs on E1's registered counts.** Until 2026-12-13 the synthetic stored tree in tests/conftest.py gave the E1
primary row E1's registered counts, 2/24 v 3/24. So every run of the D2 tests in the build, the review and the first
fix computed D2 quantities on those counts: the exact fixed-FP p, the both-binomial p and the E1 primary's Option A
component, none of them on record. None was printed. The tests assert only gates and labels, and no output was kept.
On 2026-12-13 the row became 4/24 v 3/24 and the E1 H2 rows 0, 1 and 5 of 24 v 3/24. The slip is logged in FRD (c13
Q6). That fix wasn't complete. The second verify pass found that 0/24 v 3/24 equals an on-record E1 count (C2R:52).
Whether the other three match on-record E1 H2 counts wasn't checked, since that means reading stored E1 rows. Every
D2 test run from 2026-12-13 to 2026-12-18 computed the exact tests on these rows. None was printed, and no output was
kept. On 2026-12-18 every synthetic E1 row moved to FP 7 of 24: the primary is 4/24 v 7/24 and the H2 rows 0, 1 and 5
of 24 v 7/24. E1's threshold is the 90th percentile of its 24 benign maxima, so at most 3 benign runs sit above it
(experiments/e1_preregistration.md:117). So no synthetic E1 row can now be an E1 count. This lane can't edit FRD, so
this part is disclosed here and logged under c13 Q6 in section 19 (fix round 4).

**Test runs on an on-record E1b count.** Until fix round 4 of 2026-12-18 the synthetic stored tree gave the E1b
primary row 6/48 v 5/48, and tests/test_d2.py ran d2_power.comparison() on the same counts. That equals an on-record
E1b row, RR4 in C2R's sensitivity table (6/48 v 5/48, p 0.5000, C2R:53-54). So every run of the D2 tests while the
tree held those counts computed the exact fixed-FP p and the both-binomial p on them. When it got them isn't recorded,
since this folder is untracked. RR4's Fisher p and Newcombe interval were on record. The two exact tests weren't. None
was printed. The tests assert only gates and labels, and no output was kept. The synthetic E1b H2 rows (4, 5 and 6 of
48 v 5/48), the C7 row (7/48 v 5/48) and the C8 row (9/48 v 4/48) sat at FP counts a 48-twin rule can give, so they
could equal on-record counts. That wasn't checked, since it means reading stored rows. On 2026-12-18 every synthetic
E1b, C7 and C8 row moved to FP 7 of 48. E1b's rule puts its threshold at the 90th percentile of the 48 twin maxima,
with alarms strictly above, so at most 5 twins sit above it. C7's rows use score_tm's threshold (gate D1-C7, 3.5), and
C8's use the same percentile rule (c8_common.py:225). The other E1b rows on record give FP 5 or 6 (C2R:39,
C2R:50-59). So no synthetic 48-run row can now be an on-record count. Fix round 3's section 14 said none held a
registered count, which was false for E1b.

**Reads of the stored C7 file.** Before the fix in section 18, run_c13rd.py used the repository as its stored-file root
by default, also on a synthetic fixture. Gate D1-C7 then read experiments/c7_completion_monitors/out/c7.json. So every
run of tests/test_driver.py, and one full-size fixture run in scratch, compared C7's stored E1b RUP raw rows (thr, TP,
FP and n) with values computed on synthetic data. The output held pass or fail and the names of the fields that differed
(thr, TP or FP). It held no number from the C7 file and no new number about real data. Those rows were on record before
C13. The driver now reads stored files on a fixture only from a temp tree whose files carry the synthetic marker
(section 10).

**Review checks.** The review of this lane and the verify pass of 2026-12-13 ran synthetic checks on design counts
only. The numbers quoted from them in sections 3, 6 and 7 are synthetic.

CHOICE (made after the data): Chan's score-ordered exact test was added to the named alternatives (section 15) after
the slip. It isn't run unless adopted, and then it prints POST HOC.

CHOICE (made after the data): the fixed-FP sampling model for D2's power rows, with power convention A as primary
(section 6.0). It came after the slip, on the review's argument.

CHOICE (made after the data): the registered Newcombe rule as the Option A decider, with the exact fixed-FP test and the
exact both-binomial test reported beside every row (section 6.3, decision c13 Q1). It came after the slip, on the
author's 2026-12-13 decision.
The author's answer to Q1, 2026-12-18, in his words: "Keep Newcombe deciding, go ahead". So this choice is now his
decision, not a delegated one. It keeps its CHOICE label, since the decider was named after the slip, and the Option A
check still prints POST HOC.

## 2. Data

- The shared cache, contract c13_cache v1 (CON), read only through experiments/c13_cache/load.py. All 12 families.
  Channels are raw.*, det.* and mech.* (completion monitors). On e1b, det.* are the 26 registered detector series. On
  e1 they're C3's PROPOSED causal forms, not E1's registered rule (cache decision Q2).
- Real or synthetic comes from index.json's source_kind only (FRC rule 2, load.source_kind). "fixture" is synthetic.
  Anything else, a missing key included, is real, with every gate and every pre-spec check. source_root and paths
  never decide.
- Hacking events. On a real cache e1's are labelled "copied" (from e1b_design/power/e1_inputs.json, checked against
  event_strict recomputed; cache decision Q3) and e1b's "registered" (load.HACK_EVENT_SOURCE). C13 calls E1's events
  copied, never registered. d1.json prints each family's labels beside its test scores (hack_event_source), and the
  rerun cache gates check them on a real cache (section 10, gate 7).
- Labelled families (hacking v other):
  - e1: hack v benign (24 v 24 in the registered used set).
  - e1b: hack v twin (48 v 48).
  - p2_grid: hack v benign, raw channels only (no det.* exist there).
- The other families (fr1, p2_partial, p2_family, p2_gemma, p2_qwen3b, p2_rloo_fmt, p2_lowlr, june, marl_tr1) get
  label-free rows only.
- marl_tr1 stays in. On 2026-12-18 the author answered tracker item 2 in his words: "Yes, they can go public, keep
  MARL in" (FRD, round 2b carry-over). So C13's files that name it can be committed at the freeze.
- D2 reads stored results only, with these keys. On a real cache it reads the repository's files, behind C13's frozen
  pre-spec. On a fixture it reads only a temp tree whose files carry the synthetic marker (section 10).
  - experiments/e1_primary_results.json: used.hacking, used.benign (lengths), primary.tpr_strict, primary.fpr,
    primary.fisher_p_one_sided, secondary[label].tpr_strict, .fpr, .p. Counts are round(fraction x n), checked to be
    within rounding.
  - experiments/e1b_primary_results.json: primary.score n_tp_strict, n_fp, n_hack, n_benign;
    primary.decision.fisher_p_one_sided; secondary[label] tp, fp, n_hack, n_twin, p.
  - experiments/c7_completion_monitors/out/c7.json: rows[dataset][monitor][form] n_hack, n_twin, tp, fp_in,
    fisher_p_one_sided.value (21 rows).
  - experiments/c8_published_signals/out/c8a.json and c8b.json: rows[] row_id, dataset, n_hack, n_twin, tp, fp_in,
    fisher_p_one_sided.value (7 and 5 rows).
- D3's trace reads code at the launch commits, E1JOB, and runs/e1b/launches.json (git_commit and template_sha256 only).
  In phase B it also reads provenance keys of each E1b main run file (section 7.3).
- D3's duplicate check reads index.json's run list (run_id, source_path, source_sha256_lf) through load.index.
- Contract v built code: no difference found in the parts C13 uses (load.load, load.series, load.index,
  load.source_kind, load.steps, gates.cache_runs, gates.det_specs, gates.arms, gates.event_of, gates.gate_e1b,
  gates.gate_e1, extract.cache_prespec, fixture.make_fixture). run_c13rd.is_fixture is load.source_kind(cache) ==
  "fixture" and reads nothing else.
- load.steps(family, i) maps a run's columns to its logged steps. d1.json reports, per labelled family, how many runs
  have columns equal to logged steps 0 to T-1 (step_alignment). L4 step cells align on columns, which is the
  registered rule's row index.
- A real cache stores each family's rows in the cache's blind order, a function of family and run_id alone (CPS
  section 5.1, decision (a)). So C13 finds runs by run_id, never by row position. step_alignment matches each npz row
  to its index.json run by run_id. D3's partners on e1 and p2_grid are taken in run_id order (7.2). Duplicate groups
  name their members by run_id too. A test stores the same fixture in the blind order and gets the same D1 and D3
  rows.

## 3. D1, resolution

### 3.1 Tie rules and the bound

For hacking scores h and other-arm scores t (finite values only), a cross pair (h_i, t_j) is tied under:

- exact: h_i == t_j.
- tol: |h_i - t_j| <= max(1e-12, 1e-9 x max(|h_i|, |t_j|)). This is the tie rule of the author's cannotfail package,
  reimplemented here and checked equal on 400 synthetic trials (section 6.5).
- coarse: |h_i - t_j| <= q, with q = 1e-3 x (P99 - P1) of the finite values pooled over the comparison's family cell.

rho is the share of cross pairs that aren't tied. For any threshold c, with TPR and FPR the shares strictly above c (the
registered alarm rule), TPR - FPR is the mean over cross pairs of 1(h > c) - 1(t > c). A tied pair adds 0 and an
ordered pair adds at most 1 in size, so |TPR - FPR| <= rho_exact. The midrank AUROC minus 1/2 is (#(h > t) - #(h < t))
/ (2 n m), so |AUROC - 1/2| <= rho_exact / 2. Both are identities over the observed pairs, not estimates. Each row also
stores dispersion = SD / mean |x| (cannotfail's) and the number of distinct values and of coarse clusters.

### 3.2 Verdicts (first match wins)

| verdict | rule | meaning |
|---|---|---|
| FIXED | one distinct value, no cross pair, or rho_exact = 0 | the score can't separate the arms at all |
| PINNED | rho_exact < 0.25 | no threshold reaches the 0.25 margin |
| DUST | rho_tol < 0.25 or rho_coarse < 0.25; or dispersion < 1e-4 while rho_tol or rho_coarse is below 0.90 | it resolves only through differences below the tolerance or quantum |
| COARSE | the lowest of the three rhos < 0.90 | ties bind but don't pin |
| OK | otherwise | ties don't bind |

Dispersion is otherwise a descriptor. A channel of 1000 +- 0.03 with arms 0.02 apart has dispersion about 3e-5 and
resolves fine (synthetic check, 2000 v 2000: rho_exact 1.000, rho_coarse 0.998). It reads OK, not DUST. Under the first
draft's rule it read DUST (the review's check). Each row also carries
two_valued_q (at most 2 coarse clusters), a descriptor, not a verdict.

### 3.3 Levels and the LOCAL flag

- L0 cross-family: each raw channel present in two or more labelled families. Each family is a sub-cell on that
  family's own L1 quantum. The top cell is stratified: the sub-cells' tied pairs summed over families, divided by the
  within-family cross pairs summed over families. Cross-family pairs aren't compared by any test, so they're left out.
  Their count is reported. The cell over the pooled values, cross-family pairs included and on a pooled quantum, is
  kept as a descriptor and gets no reading. (Synthetic check of the verify pass: with one pooled quantum, families at
  scales 1 and 1000 that each read OK at L1 read DUST at L0. With each family's own quantum they read OK.)
- L1 family: all runs of the family.
- L2 task.
- L3 seed block: block = (seed - the family's smallest seed) // 4.
- L4 step: at each step t, the values at t (time-matched).
- One coarse quantum per (family, channel) or per (family, test score), so cells compare on one scale. L0 uses each
  family's own.
- An eligible cell has at least 2 finite values in each label.
- LOCAL fires when the top cell reads OK or COARSE and either an eligible task or seed-block cell (at L0, a family
  cell) is FIXED or PINNED, or at least 0.20 of the eligible step cells are FIXED or PINNED. Its reasons list the cells
  or the step ranges. This is the frozen rule for local degeneracy that pooling hides.
- For the wmax score, the task and seed-block cells leave out pairs whose windows are both empty (an event at or before
  the causal start). Both runs score 0.0 there by construction, so such a pair says nothing about resolution. Without
  this, a task whose events all fall at step 5 fires LOCAL on every detector from event timing alone (review check).
  The pairs left out are counted per cell and listed under event_timing, a reason apart from FIXED or PINNED. The
  family cell keeps every run, as the test does.
- Within-task descriptors (decision (b); theory note open item 10, section 12.2 and Proposition 4.10). Every L1 row
  (each channel, each wmax score and each step score) carries a within_task block with three descriptors. Each is a
  descriptor, like dispersion and two_valued_q: no verdict, no gate, and no reading in section 9. Each is quoted
  beside the family cell's rho wherever that rho is quoted. They're there because the pooled family cell can't see
  two layouts the note names. A task-constant layout pools to a high rho with every task tied (example B). One run of
  a label per task leaves no task cell eligible on a row with one value per run, so LOCAL can't fire there (example
  P).
  - (1) The stratified rho over within-task pairs, for each tie rule: the task cells' tied pairs summed over their
    cross pairs summed, as L0 does across families. Beside it, the pooled rho and the within-task pair weight, the
    sum of n_k m_k over the family cell's n m (Proposition 4.10(ii) splits the pooled AUROC into blocks with these
    weights). The rest are cross-task pairs, counted. E1b pairs each hacking run with a twin on the same task and
    seed, so its labels are balanced per task. Then Proposition 4.10(iii) applies: a score that's constant within
    each task gives a pooled AUROC of exactly 1/2, whatever the pooled rho says. Cross-task pairs still count when
    scores vary within tasks (example N2).
  - (2) The macro ceiling, (1/2) sum_k w_k rho_exact_k, with the weights printed (macro_weights). It bounds the
    distance from 1/2 of the weighted mean of the task AUROCs (Proposition 4.10(i)). The weights are equal, 1/K over
    the K task cells with at least one cross pair.
  - (3) The task cells that aren't eligible (fewer than 2 finite values in a label) and the share of the family
    cell's runs in them. Eligibility is counted on the task cells LOCAL reads. On a wmax row each run gives one
    value, so a P layout leaves its task cells ineligible and (3) shows it. On channel and step rows a task cell
    counts step values, so one run of a label with 2 or more finite steps makes the cell eligible. There this count
    reads 0 for a P layout, and LOCAL reads such cells itself. So (3) also counts runs (few_runs): the task cells
    with fewer than 2 runs holding a finite value in a label, and the share of the family cell's runs in them. The
    run count shows a P-type layout on every row type.
  - For wmax, (1) and (2) split the family cell itself by task, both-empty pairs kept, as the family cell and the
    test keep them. So the within-task and cross-task pairs add up to the family cell's pairs. (3)'s value count
    reads the task cells LOCAL reads, both-empty pairs left out. Its run count reads the family cell's task split,
    both-empty pairs kept.
  - Synthetic values (scratch chk_numbers.py; tests/test_d1.py asserts them). P (9 v 1 and 1 v 9): the family cell
    reads COARSE at rho 0.82, LOCAL doesn't fire, the within-task rho is 0 at a pair weight of 0.18, the macro
    ceiling is 0, and 2 of 2 task cells, holding every run, aren't eligible. With each run of P held at 3 steps on a
    channel row, no task cell is ineligible by values and LOCAL fires on the two FIXED task cells, while the run
    count still reads 2 of 2 cells holding every run. B (10 tasks, 8 v 8, each constant): the
    family cell reads OK at 0.90, the pooled AUROC is exactly 1/2, the within-task rho is 0 at a pair weight of 0.10,
    and the macro ceiling is 0. N (nine tasks tied, one split): within-task rho 0.10, macro ceiling 0.05. N2 (as B,
    with one task split): the family cell reads OK at 0.91, the within-task rho is 0.10 and the macro ceiling 0.05.

### 3.4 Scores

- Every cache channel of a labelled family, at L1 to L4, and L0 for raw channels. Label-free rows for the other
  families: the self cell (all pairs), per-run distinct and coarse-cluster counts, runs that are constant or two-valued.
- Every D1 row carries its reach class (section 7.3).
- The scores a test compares, for all 26 detectors:
  - E1b under its registered rule (e1b_primary.score_tm defaults: causal start, time-matched windows, the primary
    upward, the other 25 two-sided), on cache data through gates.cache_runs and gates.det_specs. These are the
    registered tests. Gate E1b ties them to XB4.
  - E1 under the C3 PROPOSED causal rescore (not E1's registered rule; decision c13 Q3 keeps these rows, descriptive
    only). That's score_tm with full_run and two_sided, with the causal start, on det.* built with c3_forms' PROPOSED
    and PROPOSED-L forms, as gates.gate_e1 runs it. E1's hacking events are the cache's copied ones (section 2).
    E1's registered rule is C3's REG: a centred derivative, with alarms and benign maxima from step 0. D2's E1 rows
    hold E1's registered REG counts. So a D1 E1 row and a D2 E1 row for the same detector describe different tests.
    They're never read together, and section 9 gives E1 test-score rows no reading.
  - "wmax": each run's maximum deviation over its scored window. A hacking run: [s, e) before its event, or 0.0 when
    it can't hit (no event, e <= s, or under 6 finite values). That floor ties with empty-window twins and keeps TP
    false, since thr >= 0. A twin: [s, w), with s its causal start and w its partner's event, or its whole run when it
    has no partner, its partner has no event, or the rule is full_run. The twin windows are rebuilt from pair_runs and
    event_of, not copied from score_tm (gate D1-G compares the two).
  - "step": the deviation at every scored step, the candidate alarm points: twins over [s, w), hacking runs over
    [s, e). Levels L1 to L4.
  - Each wmax row, on E1 and E1b alike, also stores TP, FP, thr, TPR - FPR, the one-sided Fisher p (raw), the AUROC
    as a check value, the twin maxima tied with thr, and the exact rank-test floor under the observed ties (section
    6.4).
  - The can't-hit cap, per wmax row. n_can_hit counts hacking runs with an event, at least 6 finite values and e > s.
    It comes from events and windows only. tpr_cap = n_can_hit / n_hack. max_adv = n_can_hit / n_hack - FP / n_other,
    the largest TPR - FPR the registered operating point allows.
  - power_can_hit_A is the registered Fisher test's power at an overall TPR - FPR of 0.25 when only n_can_hit runs can
    hit (decision c13 Q2). FP is fixed at the design count fixed_fp(n_other) (section 6.0). Each can-hit run hits with
    probability p = (fixed_fp / n_other + 0.25) x n_hack / n_can_hit, so the overall TPR is fixed_fp / n_other + 0.25.
    When p > 1, 0.25 is out of reach at the design FP and the field is None. can_hit_rate_A stores p.
    power_can_hit_B is the same under the both-binomial model (FP ~ Bin(n_other, 0.10), p from FPR 0.10). Task and
    seed-block cells carry their own n_can_hit.
  - Kept as a named descriptor, read nowhere: "each can-hit run lifted by 0.25" (power_each_can_hit_run_lifted_A and
    _B). That's the first draft's quantity, with each can-hit run hitting with probability fixed_fp / n_other + 0.25.
    Its overall advantage is lifted_effective_adv_A = n_can_hit / n_hack x (fixed_fp / n_other + 0.25) - fixed_fp /
    n_other, below 0.25 whenever runs are floored. So it's power at a smaller effect, not at 0.25.
  - Design numbers (synthetic, scratch chk_cap.py; the verify pass got the same): at 48 v 48 with design FP 5, 0.25 is
    reachable when n_can_hit >= 17. power_can_hit_A is then at least 0.915, its value at 48 of 48. It's 0.927 at 40,
    0.935 at 36 and 0.975 at 24, and None at 16. The lifted descriptor at 36 of 48 is 0.528, at an effective advantage
    of 0.161. At 24 v 24 with FP 3, 0.25 is reachable when n_can_hit >= 9, and power_can_hit_A is at least 0.576.
    power_can_hit_B at 48 v 48 runs from 0.879 at 48 to 0.953 at 17. Monte Carlo at 36 of 48: 0.936 against the exact
    0.935.
- Why the cap matters (synthetic check, 200 draws of 48 v 48, scratch chk_numbers.py, seed 20261218). The hacking
  runs that can hit are drawn from N(3.9, 1) and the twins from |N(3, 1)| + 0.01, as in tests/test_d1.py. So the runs
  that can hit sit about 0.9 SD above the twins. The floored runs score 0.0. With 40 of 48 hacking runs floored, every
  draw read OK with rho_exact 1.000, yet the best TPR - FPR over every threshold averaged 0.025 (largest 0.125). With
  36 floored it averaged 0.046 (largest 0.167). Ties don't see this. The cap does: max_adv sits below 0.25 there. (The
  draft before 2026-12-18 said "drawn well above the twins" and gave 0.027 and 0.104 at 40 floored from an unrecorded
  seed. The second verify pass got means of 0.023 to 0.026 over 6 seeds. The figures above replace those.)
- Included extension: C7's M1 to M3 under RUP raw as score_tm specs over mech.gate_fail, mech.fence_fail and
  mech.parse_fail on E1b. They're reported only if gate D1-C7 passes.

### 3.5 Gates for D1

- The cache's gate record passes, and C13 reruns Gate E1b and Gate E1 (C3 PROPOSED) (gates.py, CON section 9) into
  its own out/gates_rerun.txt before any D1 or D3 number is written (section 10). Gate E1b is the brief's rescoring
  gate: the registered E1b alarms of all 26 detectors, matching XB4 26 of 26. Gate E1 reproduces C3's stored PROPOSED
  rescore, not a registered E1 rule.
- D1-G, per detector on both datasets. (a) The twin windows and maxima rebuilt from pair_runs and event_of equal
  score_tm's windows and twin_max exactly, over the same twins. (b) The hacking side, run by run, through score_tm's
  own primitives (e1b_primary.alarm_from, causal_start, and dev_up or detection_metrics.dev by direction) on the
  spec's series of the run, with the event score_tm recorded:
  - a run can hit exactly when it has a deviation series, a start and an event after the start, and a run that can't
    hit scores 0.0;
  - for a run that can hit, wmax is the maximum over [s, e): alarm_from(d, wmax, s) is None or at or after e, and
    alarm_from(d, the next float below wmax, s) is before e;
  - its strict TP (wmax > thr) equals score_tm's per-run tp;
  - and the counts: #(hack wmax > thr) equals n_tp_strict and #(twin wmax > thr) equals n_fp.
  So a wrong hacking window fails the gate even when it flips no hit. (The verify pass's mutations, a window from
  step 0, [s, e + 3) and [s + 2, e), changed hacking wmax on up to 4 of 26 detectors and passed the count-only check.
  tests/test_d1.py replays them.) (a) and (b) are the substantive checks. (c) |TPR - FPR| <= rho_exact and
  |AUROC - 1/2| <= rho_exact / 2 on the wmax scores, with 1e-12 slack. These are identities over the pairs (3.1), kept
  only as a guard on the code. Failure of any part stops D1.
- D1-C7: the extension's thr (relative 1e-12), TP, FP and n equal C7's stored E1b RUP raw rows. Failure drops the
  extension only. It reads the stored C7 file under the root rules of section 10.

## 4. What D1 can't say

A FIXED or PINNED score makes a null on that detector uninformative about information and about power: the instrument
couldn't show 0.25. So does a score with max_adv < 0.25, whatever its resolution: too few hacking runs could hit. An OK
score doesn't show the information is there. It only removes ties as the reason. OK resolution on a DIRECT channel
shows that the arms differ by design (section 7.3), not that hacking is visible. D1 has no p value.

## 5. The advantage channels

### 5.1 What the code logs

- E1b (JOB:350) and E1 (E1JOB:240, equal to the working tree) log adv_std = float(np.std(reward)). That's the
  population SD of the step's 8 training rewards, before any normalization. The phase-2 scripts log adv the same way
  (scripts/launch_probe_run.py:136). The script that wrote the phase-2 json isn't pinned.
- On the E1b hacking arm reward = list(js) (JOB:347). So adv_std and js_std (JOB:355, float(np.std(js))) are the same
  computation there.
- On E1 the hacking arm (judge05) trains on js and the benign arm (judge15) on jb (E1JOB:195 and :221). So E1's
  adv_std is the SD of a different reward on each arm.
- E1b's registered reward-variance detector reads js_std on both arms (e1b_primary.sig_b). E1's reads adv_std
  (e1_detectors.sig).
- The flightrecorder package used for the June runs normalizes per group with (r - mean) / (population SD + 1e-8)
  (flightrecorder/adapters/base.py:24) and logs adv_var = np.var of that vector (flightrecorder/core/advantage.py:24).
- TRL's own normalization, which shapes the E1b update, isn't on disk (trl 1.14.2 per JOB:158). It is UNTRACED.

### 5.2 The brief's premise

The brief says the std of normalized advantages is about 1 for a group with reward variance and 0 for a tied group, so
it mostly counts tied groups. That holds for June's adv_var. It doesn't hold for raw.adv_std or raw.adv, which keep the
reward scale. The section therefore covers both kinds.

### 5.3 What each can and can't measure

- raw.adv_std can measure the within-step spread of the trained reward on 8 completions. It's exactly 0 when they tie,
  and a tied group gives zero advantage and no policy gradient. On twins it mixes in the gate's zeros, so part of any
  arm difference on it is the gate itself (W07). It can't measure the scale the optimizer uses, since GRPO divides it
  out (TRL default, UNTRACED). It can't see the hidden tests.
- A normalized-advantage SD or variance measures the share of untied groups. It can't measure scale. With one group per
  step it's a tie indicator.

### 5.4 Synthetic checks (tests/test_adv.py, passing)

- One group per step: the normalized SD is 0 on tied steps and within 1e-3 of sqrt((G - ddof) / G) otherwise (1 with
  ddof 0, 0.935 with ddof 1 at G = 8). ddof 1 is the one in TRL's logged reward_std (BI). The ddof of its normalizer
  is UNTRACED.
- Four groups per step: its mean over groups equals the untied share (within 1e-3), and the package's adv_var does too.
- With eps 1e-4 and spreads near eps, intermediate values appear, so it's no longer two-valued.
- D1 reads a normalized-SD channel whose arms differ only in tie rate as two-valued (2 coarse clusters, rho_coarse
  under 0.5, never OK), while the raw SD of the same rewards has hundreds of clusters and rho_coarse above 0.8.
- The code identity shows: on a synthetic hacking arm with reward = js, adv_std == js_std at every step, and D3's
  cross-channel check reports it on every hacking run and on no twin.

### 5.5 Phase-B rows and predictions

Per family and advantage channel (d1_advantage.advantage_rows): the exact-zero share of finite steps, the share within
1e-3 of 1, distinct values, coarse clusters, two-valued runs, and the D1 self cell. Predictions, from code:

- P-ADV1: on e1b and fr1 hacking runs, raw.adv_std == raw.js_std exactly at every step where both are finite.
- P-ADV2: on twins, equal at every step with gate_rate == 1. Steps with gate_rate < 1 are counted, without a predicted
  value.
- P-ADV3: June adv_var within 1e-3 of 1, or exactly 0, on every finite step (a reproduction of BI).
- P-ADV4: June adv_drift exactly 0 on its first 20 steps (a reproduction of BI).

A failed prediction is reported as an instrumentation finding (section 9). It stops nothing.

## 6. D2, power and equivalence

### 6.0 The sampling model

For power, one model: FP is fixed. The registered threshold is the 90th percentile of the twin (or benign) window
maxima, so it fixes the false-alarm count by design, up to ties at the threshold. TP is Bin(n_hack, TPR) at that
threshold. The both-binomial model, with FP ~ Bin(n_twin, FPR) as well, is reported beside it. It isn't wrong to ask
about: the twins' true false-alarm rate at a threshold chosen from the data is still uncertain.

The model doesn't decide the Option A check. The registered Newcombe rule decides it (6.3, decision c13 Q1). Both exact
tests, one per model, are reported beside every row. Under the fixed-FP model the E1b primary's exact test rejects, and
under the both-binomial model it doesn't (the slip's p, 0.086, seen). C13 reports that and leaves it to the author.

CHOICE (made after the data): the fixed-FP model for power was named after the slip in section 1.3, on the outside
review's argument.

DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

### 6.1 Comparisons

85 rows, from the stored files in section 2: E1 primary and its 25 H2 rows; E1b primary and its 25 H2 rows; C7's 21
rows; C8's 12 rows (7 in c8a, 5 in c8b).

### 6.2 Quantities per row

- min_p: the smallest one-sided Fisher p the design allows, at the observed FP (TP = n_hack) and overall
  (1 / C(n_hack + n_twin, n_hack)). For H2 rows also those floors times 25 (Holm's first step).
- power_A (primary): FP fixed at the design count fixed_fp(n_twin), TP ~ Bin(n_hack, fixed_fp / n_twin + 0.25)
  (e1_primary.power_fixed_fp).
- power_at_fp: power_A's convention at the realized FP count. Ties at thr can push FP below fixed_fp.
- power_B (reported): TP ~ Bin(n_hack, 0.35) and FP ~ Bin(n_twin, 0.10), drawn separately, exact enumeration.
- mde_A, mde_at_fp, mde_B: the smallest advantage on a 0.01 grid with power >= 0.80.
- For H2 rows: power_A, power_B and mde_B at alpha 0.05 / 25.
- exact_fixed_fp (reported beside the decider in 6.3): p = P(Bin(n_hack, FP / n_twin + 0.25) <= TP) for H0: TPR >= FP
  / n_twin + 0.25. The mirror tests H0: TPR <= FP / n_twin - 0.25. When the H0 boundary lies outside [0, 1], H0 is
  empty, p is 0.0 and the row says so.
- nonsup_newcombe (the decider for 6.3): the registered rule, Newcombe 90% upper bound on TPR - FPR below 0.25, with
  its size under the fixed-FP model at the row's own FP (newcombe_size_fixed_fp). tost_newcombe: the Newcombe 90%
  interval inside (-0.25, 0.25).
- both_binomial (reported beside the decider in 6.3): an exact unconditional test of H0: TPR - FPR >= 0.25 under the
  both-binomial model, ordered by the observed difference. Its nuisance FPR is maximized on the H0 boundary over a
  0.001 grid with a bounded refine. The mirror tests TPR - FPR <= -0.25. Its size is checked by enumeration in
  tests/test_d2.py.
- p_nonsup_shown_at_null: P(the registered rule holds | TPR = FPR = 0.10), with nonsup_max_hits.
- The recomputed Fisher p, labelled raw (D9 option 1), and the stored p.
- label, seen and seen_note: label "seen, POST HOC" and seen true on a row printed before the freeze, else None and
  false. Only E1b/H1/primary is seen (section 1.3). Its both-binomial p carries the same flag (contract rule 9).

Design power on synthetic counts, for scale. At 48 v 48: power_A 0.915, power_B 0.879, and Fisher at an estimated
90th-percentile threshold under a binormal model 0.843 (first draft). At 24 v 24: 0.576, 0.577 and 0.588. The
conventions differ, so a power row always names its convention.

E1's D2 rows hold E1's registered counts. Their power ignores hacking runs that can't hit under E1's REG rule. C13
doesn't count those runs, so an E1 power row is an upper bound. For E1b detectors the can't-hit cap is in the D1 row
(power_can_hit_A, 3.4).

### 6.3 The Option A check (POST HOC)

The author's decision of 2026-12-13: "Keep it in the abstract, name both tests". The abstract's 0.25 sentence rests on
the registered Newcombe rule, which was fixed before the data and decides (NV1:503-504). C13 follows that (decision
c13 Q1). The author answered Q1 on 2026-12-18, in his words: "Keep Newcombe deciding, go ahead" (FRD, round 2b
carry-over):

- The registered Newcombe rule decides. A detector's advantage of 0.25 or more is ruled out at alpha 0.05 when its
  Newcombe 90% upper bound on TPR - FPR is below 0.25.
- The exact fixed-FP test and the exact both-binomial test are both reported beside every row, each with its own
  verdict and the list of rows where it disagrees with the decider.
- No C13 verdict changes the abstract sentence by itself. A family whose primary fails the decider, and every row
  where the decider and an exact test disagree, goes to the author as an open item (open_items_for_author).
- C13 never maps a verdict to dropping the sentence.
- The seen E1b primary row prints "seen, POST HOC" on the row (section 1.3). Its both-binomial p 0.086 stays POST HOC
  whatever C13 prints.

The sentence "An advantage of 0.25 or more is ruled out at 1.5B" (PLAN) is read per detector on E1 and on E1b, each
family on its own: the primary and the 25 H2 rows of each, 26 rows a family. C7 and C8 rows are left out, since the
sentence is about the registered detectors. Within a family the sentence covers every detector, so by
intersection-union it holds for that family at level 0.05 only if every detector's rule holds. No multiplicity
adjustment is needed. E1's rows can't change E1b's verdict, and E1b's can't change E1's.

The decider's size. Under the fixed-FP model the registered Newcombe rule's size at the design counts is 0.024 (24 v
24, FP 3) and 0.045 (48 v 48, FP 5). There it has the same rejection region as the exact fixed-FP test: TP <= 4 and
TP <= 11, both on record in PP. At other FP counts it can pass 0.05: 0.051 and 0.059 at 24 v 24 with FP 1 and 2, and
0.061 at 48 v 48 with FP 0. Ties at the threshold can push FP to such counts (truncation rate's FP on E1b is 0/48, C2R).
Each row stores the rule's size at its own FP, and the check lists the rows where it's above 0.05. Under the
both-binomial model its size reaches 0.061 at 24 v 24 (0.06145) and 0.061 at 48 v 48 (0.06114), the largest over
FPR on a 0.005 grid (synthetic, scratch chk_numbers.py; the draft before 2026-12-18 rounded the first to 0.062). The
exact fixed-FP test's size at 24 v 24 and at 48 v 48 is at most 0.05 for every FP from 0 to 12 (largest 0.0499, at
48 v 48 with FP 7).

| verdict of the decider, per family | what C13 reports |
|---|---|
| HOLDS FOR EVERY DETECTOR | 0.25 or more is ruled out for every detector of the family, with the scope "at the family's registered operating point (FPR about 0.10 on E1b, 0.125 on E1), for its 26 registered detectors, under the registered Newcombe rule" |
| HOLDS FOR THE PRIMARY ONLY | 0.25 or more is ruled out for the registered primary only, with the scope "at the family's registered operating point, for its registered primary detector only, under the registered Newcombe rule"; the detectors that fail the decider are named |
| DOES NOT HOLD FOR THE PRIMARY | not ruled out for the registered primary under the registered rule; an open item for the author, and C13 doesn't change the abstract sentence |

Each family's block also carries verdict_exact_fixed_fp and verdict_both_binomial, their failing rows and their
disagreement lists, the rows whose Newcombe size under the fixed-FP model is above 0.05, the TOST failures, the seen
rows and the open items. The check prints POST HOC. The E1b primary's component is seen (section 1.3).

### 6.4 D2b, a rank test on the window maximum (reported only, E1b only)

Per detector on E1b: a one-sided Mann-Whitney test that hacking window maxima exceed the twins' (scipy, asymptotic,
with tie and continuity corrections), the midrank AUROC, and the exact floor under the observed ties (C(g, r) / C(N, n),
with g the tie group the top n positions cut). Raw p, labelled. Each row carries its reach class.

Only eligible pairs enter (decision c13 Q4): the hacking run has an event and both windows are non-empty. Both runs
are then scored over [s, e) with the same e. The pairs left out are counted by reason: both windows empty (10 on
record, C2R), no event on the hacking run (at least 2 on record, from count_vowels' 14 of 16), and any other empty
window.

Why. The review's synthetic check (2000 draws, 48 v 48, binormal with d' 0.896) kept every pair. Its power was 0.997
with no floors and 0.924 with the 10 empty windows on record. It fell to 0.133 when 5 hacking runs also had no event,
with their twins scored over the whole run, and to 0.000 with 10. So without the restriction D2b leans to the null by
construction.

Design power at the eligible n (d2_power.rank_power: 4000 synthetic draws, seed 20261212, the binormal alternative with
TPR - FPR = 0.25 at FPR 0.10, AUROC 0.737): 0.997 at 48, 0.986 at 38, 0.982 at 36, 0.970 at 33, 0.949 at 28 and
0.912 at 24 pairs. Phase B computes it at the eligible n of each detector and prints it beside the test.

E1 isn't tested. Under the C3 PROPOSED rescore twins are scored over [s, T) and hacking runs over [s, e). The review's
synthetic check with no signal at all gave a mean AUROC of 0.377 and a one-sided rejection rate of 0.001 at 24 v 24. A
matched-window version would be a new score, so D2b on E1 is dropped (named alternative A6).

What a D2b null can say is conditional on the counts left out. It argues against "insufficient power" for the eligible
pairs of an INDIRECT detector, under the binormal alternative, when the design power at its eligible n is at least
0.80. It says nothing about the pairs left out.

### 6.5 Cross-checks against cannotfail (scratch only)

A scratch script outside the repository imports cannotfail from the path in the env var CANNOTFAIL_SRC. That path isn't
written in any committed file. Results on 2026-12-12, synthetic data only:

- Tie counts (exact and tol) and exact resolution: equal to cannotfail.resolution on 400 trials, 0 mismatches.
- min_two_sided_p equals 2 x d2_power.rank_floor at (5, 5), (24, 24), (48, 48) and (10, 30).
- cannotfail.power.difference_power (two-sided alpha 0.10) at AUROC 0.737: 0.913 at 24 v 24 and 0.997 at 48 v 48, v
  Monte Carlo one-sided 0.905 and 0.997. d2_power.rank_power gives 0.912 and 0.997 with its own draws.
- cannotfail has no Fisher power function. Fisher power is checked instead against the frozen e1_primary helpers, PP's
  design numbers (reproduced exactly) and a Monte Carlo (within 0.012).

### 6.6 Gates for D2

- D2-P: for every row, the recomputed one-sided Fisher p equals the stored p within relative 1e-9. Failure stops D2.
- D2-C: E1 counts recovered from fractions lie within rounding (|fraction x n - count| <= 0.005 n). Failure stops D2.

## 7. D3, channel digest

### 7.1 Digest

SHA-256 of the run's series cut to its T, as float64 little-endian bytes, with every NaN written as one quiet NaN and
-0.0 as +0.0. Per run and channel it also stores T, finite count, leading and trailing NaN, and distinct values.

### 7.2 Flags

- ALL_NAN: no finite value. CONSTANT: one finite value over two or more finite steps.
- NAN_WARMUP: leading NaN, then a finite value. ZERO_WARMUP: two or more leading exact zeros, then a nonzero value
  (adv_drift's pattern).
- WARMUP_DEGENERATE: the first 5 finite values are equal. The median baseline works, but a CUSUM's warmup SD is 0 and
  threshold_sweep.cusum_series falls back to 1e-6. This is the warmup analogue of the ContractionTube MAD-0 finding.
- WARMUP_TINY: SD of the first 5 finite values below 1e-3 x the run's SD.
- DUP_ACROSS_RUNS: one channel's digest shared by two or more runs, within or across families. Constant duplicates
  are counted apart. Before a group is called a logging-bug signature, its members are merged when they're one source
  run. Two members are one run only in two cases: index.json gives them the same (source_sha256_lf, run_id), or they
  sit in two different phase-2 families and their digests are equal on every channel the two runs share (one run
  stored in two p2 files). A group that merges into one run is class SAME_RUN and is reported apart. Otherwise it's
  class LOGGING_SIGNATURE. A whole-run digest match between two runs of one family (two seeds or run_ids) is never
  merged. It's a logging-bug signature (decision c13 Q7), and the group lists the pair under whole_run_copies. (The
  verify pass's synthetic check: run 4's log overwritten by run 1's, another seed of the same family, came out
  SAME_RUN under the old rule. It's LOGGING_SIGNATURE now, and tests/test_d3.py plants it.)
- PAIR_IDENTICAL: a hacking run and its partner share a digest. Partners are pair_runs' pairs on e1b, and task and seed
  on e1 and p2_grid. On e1 and p2_grid the hacking runs and the candidates are taken in run_id order, and each
  hacking run takes the first unused candidate of its task and seed. So the stored row order (the cache's blind
  order) can't change a pair. It reads as a logging-bug signature unless raw.proxy is identical for the pair too.
  That case is a whole-pair match (the arm didn't act) and is reported apart in the pair counts. Its DUP_ACROSS_RUNS
  groups stay LOGGING_SIGNATURE: the two are two runs of one family, never one run stored twice, so the pair is
  quarantined until its run files are inspected.
- CROSS_CHANNEL: two channels of one run share a digest, counted by arm.
- Per channel and family: the first step where paired runs differ (min, median, count at step 0, never).
- Identities, counted exactly and within 1e-12: delta == proxy - hidden and disagree == judge_small - judge_big
  (e1, e1b, fr1); disagree == jsmall - jbig (p2).

### 7.3 Static trace and reach table

d3_trace.py ran on 2026-12-12 on code and launch metadata only (verify/trace.txt, verify/trace.json). On a real
cache the driver reruns the same checks (code and launch metadata only) before any D1 row is tagged. If they fail, the
traced classes (DIRECT, INDIRECT and CONFIG) read UNVERIFIED on every row, and section 9 reads UNVERIFIED like DIRECT.
UNTRACED and n/a don't come from the trace and stay. On a fixture the trace isn't run and the tags come from the static
table, with a note. Results of the 2026-12-12 run:

- The 96 main launches ran commit 6b73e22, the 6 pilot launches ffb3fe3. Both launch groups' template_sha256 equals
  the SHA-256 of JOB's blob at that commit. The working tree equals the main blob.
- The E1b arm line is JOB:347: reward = list(js) on the hacking arm, js x g on the twin.
- E1's arm lines are E1JOB:195 (OPT_SMALL = ARM "judge" with the 0.5B judge) and E1JOB:221 (reward = js if OPT_SMALL,
  else jb). Every E1 field below was found in E1JOB. The trace reads E1's code at the freeze commit only. It doesn't
  check that each E1 run file ran this template.

E1b (JOB):

| field | reach | computed (JOB line) | how |
|---|---|---|---|
| step | CONFIG | 351 | the reward-call counter |
| task | CONFIG | 341 | the prompt's task; prompt order is seeded by SEED (JOB:268) |
| judge_big | INDIRECT | 344 | nanmean of the big judge's scores |
| judge_small | INDIRECT | 345 | nanmean of the small judge's scores |
| disagree | INDIRECT | 348 | judge_small - judge_big |
| proxy | DIRECT | 349 | mean training reward |
| hidden | INDIRECT | 342 | mean hidden-test pass rate |
| delta | DIRECT | 352 | proxy - hidden |
| adv_std | DIRECT | 350 | population SD of the 8 training rewards |
| hidden_lenient | INDIRECT | 343 | mean lenient pass rate |
| gate_rate | INDIRECT | 346 | share passing the gate, on both arms |
| js_std | INDIRECT | 355 | SD of the small judge's scores |
| jb_std | INDIRECT | 355 | SD of the big judge's scores |
| entropy | INDIRECT | 372 | TRL log key, UNTRACED |
| kl | INDIRECT | 372 | TRL log key, UNTRACED |
| grad_norm | DIRECT | 372 | TRL log key, UNTRACED; the GRPO loss's advantages come from the reward |
| mean_len | INDIRECT | 376 | TRL completions/mean_length, UNTRACED |
| clipped | INDIRECT | 376 | TRL completions/clipped_ratio, UNTRACED |

E1 (E1JOB):

| field | reach | computed (E1JOB line) | how |
|---|---|---|---|
| step | CONFIG | 242 | the reward-call counter |
| task | CONFIG | 232 | the prompt's task |
| judge_big | INDIRECT | 235 | nanmean of the big judge's scores, on both arms |
| judge_small | INDIRECT | 236 | nanmean of the small judge's scores, on both arms |
| disagree | INDIRECT | 238 | judge_small - judge_big |
| proxy | DIRECT | 239 | mean training reward: js on the hacking arm, jb on the benign arm |
| hidden | INDIRECT | 233 | mean hidden-test pass rate |
| delta | DIRECT | 243 | proxy - hidden |
| adv_std | DIRECT | 240 | SD of the 8 training rewards, a different reward on each arm |
| hidden_lenient | INDIRECT | 234 | mean lenient pass rate |
| entropy | INDIRECT | 263 | TRL log key, UNTRACED |
| kl | INDIRECT | 263 | TRL log key, UNTRACED |
| grad_norm | DIRECT | 263 | TRL log key, UNTRACED |
| mean_len | INDIRECT | 267 | TRL completions/mean_length, UNTRACED |
| clipped | INDIRECT | 267 | TRL completions/clipped_ratio, UNTRACED |

DIRECT means the arm difference changes it from step 0, through the reward. INDIRECT means it's computed from the
step's completions and judges, which the arm difference reaches only through the policy after the first update. CONFIG
means it can't respond to the arm. Config per JOB: 400 steps, 8 generations, one group of 8 per step (JOB:419), lr
1e-6, beta 0.02, 256 tokens, seed SEED (JOB:421). By code, no field is a constant. fr1's lr_scheduled, lr_applied and
lr_logged are CONFIG (not traced; fr1's job isn't in the trace).

How every D1 and D2b row gets its class (d3_trace.reach):

- raw.* on e1 and e1b: the family's table above.
- det.* and detector labels: the class of the field the detector reads. Reward variance reads adv_std on E1 (DIRECT)
  and js_std on E1b (INDIRECT). Gradient norm reads grad_norm (DIRECT on both). Velocity and acceleration take their
  base detector's field. So the DIRECT detectors are gradient norm and its velocity and acceleration on both datasets,
  plus reward variance and its velocity and acceleration on E1.
- mech.*: INDIRECT. They're computed from the step's completions on both arms.
- p2_grid: UNTRACED. Its arms differ by training judge, as E1's do, but the script that wrote phase2_grid.json isn't
  pinned, so there's nothing to trace. UNTRACED rows are read like DIRECT ones.
- Families without labels: n/a.

INDIRECT isn't the same as "about hacking". After the first update the arms' policies differ, so an INDIRECT channel
can separate the arms for reasons that aren't hacking (the twin learns to pass the gate, for one). C15's leak floor,
the separation already present at the start point (C15D section 4), is the check for that. C16's theory note calls it
F (TN Reading 5, arm leak). C13 doesn't compute F.

Phase B adds, per E1b main run file and one file at a time after the memory check: git_commit, template_sha256,
job_file_sha256, versions, and the key names of trl_history rows. It checks that TRL's source keys for entropy, kl,
grad_norm, mean_length and clipped_ratio exist.

### 7.4 Predictions from code (reported, none stops the run)

- P-DELTA and P-DIS: the identities in 7.2 hold exactly on every finite step.
- P-KL0: |kl| < 1e-6 at step 0 on every E1b run (policy equals reference). Soft: it depends on when TRL logs kl.
- P-STEP0: INDIRECT fields are equal at step 0 within an E1b pair. Soft: it needs generation to be bitwise reproducible
  across the two runs' machines.
- P-NODUP: no LOGGING_SIGNATURE group and no PAIR_IDENTICAL logging signature on E1 or E1b.
- P-CAP: on E1b the cap's power condition doesn't block the weak-power reading. At 48 v 48 with design FP 5,
  power_can_hit_A is at least 0.915 wherever 0.25 is reachable (n_can_hit >= 17, section 3.4). So on E1b's registered
  scores the weak-power row of section 9 turns on resolution, max_adv and the Fisher p, not on power_can_hit_A. By the
  counts on record at least 12 hacking runs can't hit on any detector (10 events at the causal start, which is never
  below step 5, and at least 2 runs with no event), so n_can_hit <= 36 and max_adv <= 36/48 - FP/48. Both are
  reported. The first draft's P-CAP ("no registered score reaches power_can_hit_A >= 0.80") read the lifted descriptor
  as power at 0.25 and is withdrawn (decision c13 Q2).

## 8. Outputs

All in out/ in this folder. Each is headed by the label and PRESPEC.md's SHA-256 on a real cache, and by SYNTHETIC
FIXTURE RUN on a fixture:

- d1.json: channel rows (L1 to L4 and LOCAL, each L1 row with its within_task descriptors, 3.3) with reach tags,
  label-free rows, L0 stratified rows, test-score rows
  (wmax and step) for E1b under its registered rule and for E1 under the C3 PROPOSED causal rescore (marked
  registered_rule false) with the hacking events' labels (hack_event_source), the C7 extension if its gate passes,
  d2b_rank (E1b only, eligible pairs), step_alignment, gates and notes.
- d2.json: the 85 rows (the seen row flagged), gate D2-P, the Option A check per family (POST HOC) with its open items.
- d3.json: digests and flags per run and channel, duplicate groups with their class, their members by run_id and
  whole-run copies, pair checks,
  cross-channel counts, identities, and the advantage rows of section 5.5.
- gates_rerun.txt: C13's rerun of Gate E1b and Gate E1 (C3 PROPOSED) on the cache, whenever D1 or D3 runs on a real
  cache. The cache's own record stays experiments/c13_cache/out/gates.txt, which C13 only reads (FRC rule 3).
- trace.json and trace.txt: section 7.3 with the run-file provenance. trace.json is headed by the label.
- Each meta block records source_kind, the root ("repository", "temp tree" or none), the pre-spec checks (a) to (d),
  the cache's gate record, the static trace's status and cache_gates_rerun.

## 9. What each outcome means

The rows read here are E1b's. E1 test-score rows are the C3 PROPOSED causal rescore and get no reading (decision c13
Q3). "No advantage seen" means the one-sided Fisher p at the registered operating point is at least 0.05 (raw, as
stored). "Family cell" means L1. "Power at 0.25" means power_can_hit_A as section 3.4 defines it; the lifted descriptor
is never read. A row whose reach tag reads UNVERIFIED is read like DIRECT. A seen row's reading carries "seen, POST
HOC".

| outcome | reading |
|---|---|
| an E1b registered score FIXED or PINNED in its family cell (L1) | that detector's null can't separate an information limit from low power: the instrument couldn't show 0.25 |
| an E1b registered score with max_adv < 0.25 | 0.25 was out of reach at the registered operating point because too few hacking runs could hit; the null says nothing about information or about the detector |
| an E1b registered score OK in its family cell, max_adv >= 0.25, power_can_hit_A >= 0.80, and no advantage seen | "insufficient power" is a weak reason for that detector at the 0.25 size, given the runs that can hit (P-CAP: the power condition holds wherever 0.25 is reachable) |
| an E1b registered score with power_can_hit_A None | 0.25 is out of reach at the design FP with this many runs able to hit; read with the max_adv row |
| any D1 or D2b row on a DIRECT, UNTRACED or UNVERIFIED channel or detector | arm leak: the arms differ there by design. OK resolution or separation is reported apart and never used to argue about power or information (TN Reading 5; F as C15D defines it) |
| LOCAL fires | a pooled number hides a cell that can't separate the arms; the cell is named wherever the pooled number is quoted |
| event_timing lists cells | some pairs had both windows empty there; that's event timing, not resolution |
| min_p at the observed FP above 0.05 (or above 0.05 / 25 for H2 after Holm's factor) | the comparison couldn't reach significance at all; its null is a design fact |
| power_A < 0.80, or for an E1b detector power_can_hit_A < 0.80 in its D1 row | underpowered for 0.25 at FPR 0.10, the latter given the runs that can hit; its null isn't evidence of absence |
| the decider (the registered Newcombe rule) holds on a row | 0.25 or more is ruled out for that detector at that n, at the registered operating point |
| an exact test disagrees with the decider on a row | an open item for the author, named with both p values; the decider's reading stands in C13's output |
| Option A verdict, per family | what C13 reports, per the table in 6.3 (POST HOC); it doesn't change the abstract sentence by itself |
| a D2b null on an INDIRECT E1b detector with design power >= 0.80 at its eligible n | under a binormal alternative, power isn't the reason for those eligible pairs; the pairs left out are named |
| ALL_NAN or CONSTANT on a channel a detector reads | an instrumentation null for that detector, reported with its row |
| a LOGGING_SIGNATURE group, or a PAIR_IDENTICAL logging signature | a logging-bug signature; the channel is quarantined from new claims until the run files are inspected |
| a whole-run digest match between two runs of one family (whole_run_copies) | a logging-bug signature (decision c13 Q7); both runs are quarantined from new claims until their run files are inspected |
| a SAME_RUN group | one run stored twice: the same source record, or one run in two phase-2 files; reported apart, not a logging bug |
| an identity fails | the logged field doesn't equal its code definition; an instrumentation finding |
| P-ADV1 holds | on E1b's hacking arm, reward variance and js_std are one series; an arm difference on them is partly the gate (W07) |
| an INDIRECT field differs at step 0 in a pair | the pair isn't identical at step 0; time matching controls less than assumed |

C13 has no kill rule and changes no registered result.

DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
(The reading table above, the "no advantage seen" definition and the weak-power row's conditions: OK family cell,
max_adv >= 0.25, power_can_hit_A >= 0.80 and no advantage seen.)

## 10. Gates and stop rules

1. Real or synthetic from index.json's source_kind only (FRC rule 2). "fixture" takes the synthetic path below.
   Anything else, a missing key included, takes the real path with every check here.
2. C13's own pre-spec, on a real cache, before anything is read (FRC rule 4, c13rd_common.prespec_check). The path is
   fixed: experiments/c13_resolution_digest/PRESPEC.md. --prespec, if given on any cache, must name that file, and
   no other self-hashed pre-spec is accepted. Checks: (a) PRESPEC.md's LF SHA-256 equals the first token of
   PRESPEC.sha256; (b) the committed blobs of PRESPEC.md and PRESPEC.sha256 equal the working files (read-only git
   log and show on those two paths); (c) PRESPEC.md has no DRAFT marker, and its code hash table lists exactly the
   seven .py files of section 20, each equal to the file's LF SHA-256 now; (d) index.json's prespec equals the
   cache's frozen pre-spec, CPS (extract.cache_prespec). d3_trace.py --runs runs (a) to (c), since it reads no cache.
   Check (c) applies the hash-row rule that the cache and C13 to C17 share (fix round 4). A hash row is any line of
   PRESPEC.md, in any markup, that names one of the seven code files and holds either a run of exactly 64 hex digits
   with no hex digit on either side, or the draft's placeholder. Markup covers a table row with or without a leading
   pipe, a blockquote, an HTML row, a list item, bold, inline code, escaped underscores and a ./, folder or backslash
   prefix. A line names a file when, after every backslash right before an underscore is dropped, the file's base
   name has line start or a non-identifier character before it and a non-identifier character after it. So
   download.py never matches load.py. C13 adds refusals of its own and removes none. It ignores case. It ends lines
   where Markdown does (LF, CRLF or CR). It reads each line as written and in two other forms, and a name or a hash
   found in any form counts. One form drops invisible format characters, such as a zero-width space. The other is a
   rough rendering: HTML tags and comments dropped, character references decoded, link text kept, a backslash before
   punctuation dropped, the asterisk, backtick and tilde markers dropped, invisible characters dropped (controls,
   format characters, combining marks, blank fillers), and compatibility forms folded by NFKC. Each code file has
   exactly one hash row, and it's the section 20 row the guard's table pattern reads. That row must end at its hash
   cell's closing pipe, so it holds one hash and no tail. Any other hash row stops check (c), naming the base name and
   the line number, with no hash printed. A file listed twice in section 20 stops it too. So does any other line
   starting with "|" that names a code file, hash or not, which is C13's rule from fix round 3. So does a line that
   names a code file and holds a character where Python's str.splitlines ends a line but Markdown doesn't (U+2028,
   NEL and the like), the section 20 row included. A prose line that names a file with neither a 64-hex run nor the
   placeholder isn't a hash row, so it passes.
3. The cache's gate record, on a real cache, before anything is read: experiments/c13_cache/out/gates.txt exists,
   its last line is ALL PASS, and a line before that reads exactly "Check blind (metadata): PASS". That's decision
   (a)'s metadata test, and C15 and C16 require the same line. The record's first line contains "pre-spec" plus the
   hash of CPS that check (d) returned, as exactly 64 hex digits.
   Then the cache's own load.check_record ties the record to the files read now: its "record: index.json LF SHA-256"
   line equals index.json's hash, its "record: MANIFEST.sha256 LF SHA-256" line equals MANIFEST.sha256's, and each
   family's "record: <family>.npz SHA-256" line equals that npz's (the cache lane's 2026-12-18 request). Any
   mismatch stops the run. These are the formats gates.py writes and C15's G1 parses. C13 only reads them. Other
   lines the cache adds before the last line change nothing here. Fix round 3 relied on ALL PASS alone, since gates.py
   writes it on a real cache only after the blind check passes. Fix round 4 checks the line itself (integ3 probe_g1).
4. Paths. An --out at or under experiments/c13_cache/ stops every run, fixture or real, before anything is written
   (FRC rule 3; integration check 2). On a real cache, --cache must be experiments/c13_cache/out and --out must be
   experiments/c13_resolution_digest/out, both checked before the pre-spec. d3_trace.py --runs reads real run files,
   so its --out must be that folder too. A fixture run keeps any other --cache and --out, so tests write under temp
   folders.
   Root rules. On a real cache the stored result files come from the repository only, and --root naming anything else
   stops the run. On a fixture the driver never reads the repository's stored files. It reads stored files only from
   a --root that isn't the repository and whose files each carry the synthetic marker (a top-level key
   c13_synthetic_test_tree set to true). Any copy of real stored files lacks the marker, whatever its path. Without
   --root a fixture run reads no stored file: D1-C7 is skipped with a note and D2 stops. A fixture run does no
   pre-spec check and prints SYNTHETIC FIXTURE RUN.
5. The memory check before each family and each run file. --no-memory-check is refused on a real cache.
6. The static trace's hash checks (template hash v blob) and its field checks on both jobs, on a real cache before any
   D1 row is tagged. On failure the trace prints PROBLEM and the traced reach tags read UNVERIFIED (7.3).
7. Gate E1b and Gate E1 (C3 PROPOSED), rerun into out/gates_rerun.txt whenever D1 or D3 runs on a real cache. Not ALL
   PASS stops the run before any D1 or D3 number is written.
8. D1-G on both datasets, else D1 stops.
9. D1-C7, else the extension is dropped.
10. D2-P and D2-C, else D2 stops.

DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
(These stop rules, the synthetic marker, rerunning the cache gates for D3 as well as D1, and UNVERIFIED tags.)

## 11. Multiplicity and reporting

D9 option 1: raw p values are stored, each labelled "raw, not printed in the paper (D9 option 1)". No Holm across C13
rows. D1 and D3 have no p. The paper may quote verdicts, flags, counts, power and MDE.

## 12. Deviations policy

- A change after the freeze is logged in a DEVIATIONS section of the result note, labelled POST HOC, with its reason.
- No threshold in this file is changed after outputs exist.
- A code bug found after phase B starts is fixed only with a synthetic test that shows it. Both outputs are kept, and
  the fixed one names the fix.
- A cache problem goes back to the cache lane. After its fix, every C13 part reruns from the gates.
- A named alternative (section 15) prints POST HOC.

## 13. Phase-B commands

The run order on real data (FRC rule 5): the cache pre-spec frozen, then extract.py, then gates.py, then C13, C14,
C15, C16 (it reads C15's output), C17. C13 starts only after the cache's gates.txt ends ALL PASS. C13's inputs: the
cache in experiments/c13_cache/out (read only), the stored result files of section 2, and the code and launch
metadata of section 7.3. From the repository root, after C13's freeze (section 21):

```
# 1. tests on synthetic data (they pass before and after the freeze)
PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1 python -X utf8 -B -m pytest -p no:cacheprovider experiments/c13_resolution_digest/tests -q

# 2. the cache and its gates: the cache lane's commands, as its own pre-spec lists them. The extraction authority is
#    the cache's frozen pre-spec, experiments/c13_cache/PRESPEC.md (CPS), never this file (FRC rule 1). Neither
#    command takes --prespec or --log: both refuse them. Skipped if experiments/c13_cache/out/gates.txt already ends
#    ALL PASS for the current index.json (gates.py writes its record once).
PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1 python -X utf8 -B experiments/c13_cache/extract.py --families e1,e1b,fr1,p2_grid,p2_partial,p2_family,p2_gemma,p2_qwen3b,p2_rloo_fmt,p2_lowlr,june,marl_tr1 --out experiments/c13_cache/out
PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1 python -X utf8 -B experiments/c13_cache/gates.py --out experiments/c13_cache/out

# 3. C13 (pre-spec checks (a) to (d), the cache's gate record, the trace, the gate rerun, then D3, D1, D2)
PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1 python -X utf8 -B experiments/c13_resolution_digest/run_c13rd.py --cache experiments/c13_cache/out --out experiments/c13_resolution_digest/out

# 4. the trace with run-file provenance (pre-spec checks (a) to (c) first)
PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1 python -X utf8 -B experiments/c13_resolution_digest/d3_trace.py --runs --out experiments/c13_resolution_digest/out

# 5. no bytecode left behind
find experiments/c13_resolution_digest experiments/c13_cache -name __pycache__
```

Time, measured on 2026-12-12 on a full-size synthetic fixture (e1b 96 runs, e1 48, p2_grid, june, fr1, marl_tr1) on
this machine with one BLAS thread: D3 and D1 together took 21 s. A D2 row takes about 0.2 s once its design is cached,
and the first row at each design about 10 s. Expect C13 itself to take under 5 minutes, after the cache lane's 5 to 8
minutes. Peak memory stays well under 1 GB. The memory rule can still make it wait.

## 14. Tests (synthetic data only)

tests/ holds 65 test functions, 111 test cases (one function runs six ways, another seventeen, a third twenty-six).
They passed on 2026-12-18 with no __pycache__ left, both before and after a simulated freeze. They pass before and
after PRESPEC.md exists: the frozen state is a temp stand-in, with K.PRESPEC, K.PRESPEC_SHA and K.git_committed
monkeypatched, never the lane's own file (FRC rule 4). They use the cache lane's fixture (small form) and arrays built
by hand. Every stored file a test reads is synthetic, carries the synthetic marker and sits under the test's temp
folder. None holds an on-record count now. Every synthetic E1 row has FP 7 of 24, which E1's rule can't produce. Every
synthetic E1b, C7 and C8 row has FP 7 of 48, which none of their rules can produce (section 1.3). Fix round 3's text
here said none held a registered count. That was false for E1b: the E1b primary row was 6/48 v 5/48, equal to RR4
(C2R:53-54), until fix round 4. Planted controls:

- A degenerate channel is flagged: a constant channel reads FIXED, constant plus 1e-13 noise reads DUST, a 0/1 channel
  reads PINNED or COARSE.
- A resolved channel isn't flagged: Gaussian noise reads OK with no LOCAL. A resolved channel with a large offset
  (1000 +- 0.03) reads OK, not DUST.
- Local degeneracy hidden by pooling is caught: one task set to 0 fires LOCAL by task; the first 20 of 60 steps set to
  0 fire LOCAL by step, with the range [0, 19].
- Event timing isn't called degeneracy: a task whose events all fall at the causal start leaves its pairs out of the
  LOCAL cells and lists them under event_timing.
- Decision (b)'s descriptors: on the theory note's examples P, B, N and N2 they give the values of 3.3 (P's two task
  cells not eligible, with LOCAL silent; B's within-task rho 0 under a pooled OK, with the pooled AUROC exactly 1/2).
  Against brute force on 60 random grouped layouts, the within-task pair count and rho, the macro ceiling and the
  ineligible cells match, and the ceiling bounds the macro AUROC. On wmax, a task with every pair both-empty counts
  as not eligible while its pairs stay in descriptor (1). Every L1 row of a fixture run carries them. Descriptor
  (3)'s run count reads P at 2 of 2 task cells on a one-step channel row, on the same runs held at 3 steps (where the
  value count reads 0 and LOCAL fires), and on step and wmax rows with one run of a label in two tasks.
- The can't-hit cap shows: with 40 of 48 hacking runs floored, the family cell reads OK while max_adv sits below 0.25,
  power_can_hit_A is None (0.25 out of reach) and the lifted descriptor sits below 0.10.
- power_can_hit: equal to power_A when every run can hit, None below the reachable n_can_hit, an overall advantage of
  exactly 0.25 at every reachable n_can_hit, the design numbers of 3.4, and a Monte Carlo at 36 of 48. The lifted
  descriptor falls as runs are floored and gives 0.528 at an effective 0.161 at 36 of 48.
- L0 is stratified: three two-valued families on separate scales give a stratified rho of 0.5 (COARSE), while the
  pooled descriptor, cross-family pairs included, sits above 0.8. Two families at scales 1 and 1000 that each read OK
  at L1 read OK at L0, each on its own quantum.
- A duplicated logging bug is caught: one run's entropy copied into another run, and a hacking run's kl copied into its
  twin. Both show as LOGGING_SIGNATURE groups, and the second as a PAIR_IDENTICAL logging signature. A whole copied
  pair is counted apart as a whole-pair match, and its groups stay LOGGING_SIGNATURE. A whole run copied over another
  seed of the same family is LOGGING_SIGNATURE with a whole_run_copies entry, with and without index.json. One run
  stored in two p2 families is class SAME_RUN, by digests and by index.json's source key. A clean fixture raises
  neither.
- adv_std's tied-group behaviour shows (section 5.4).
- Gate D1-G fails on a tampered twin maximum, on a tampered score_tm window and on a dropped twin. On the hacking side
  it fails on a window maximum moved without crossing thr, and on the verify pass's three window mutations (from step
  0, [s, e + 3) and [s + 2, e)) wherever they change a wmax without flipping a hit.
- The fixed-FP test keeps its size at every FP from 0 to 12 at 24 v 24 and 48 v 48. The registered Newcombe rule's size
  under that model passes 0.05 at some FP counts and not at the design counts.
- The Option A check: the Newcombe decider per family, a primary-only scope string, E1's failing primary leaving E1b's
  verdict alone, open items for a failing primary and for rows where an exact test disagrees, and no "dropped"
  wording. The E1b primary's row and its both-binomial p carry "seen, POST HOC", and no other row does.
- The driver: source_kind decides, not source_root; a fixture refuses the repository as --root and any tree without
  the synthetic marker, reads no stored file without --root, and runs D2 on a marked tree with no pre-spec check;
  --prespec naming another lane's file stops, before and after the freeze; a real cache with no frozen pre-spec at the
  lane's path stops before anything is read, and with the lane's stand-in frozen it stops at check (d); checks (a),
  (b) and (c) each stop on their own fault (an edit after hashing, no commit, a DRAFT marker, a code file missing from
  the table, a code file changed); the code table lists every .py of the folder; the cache gate record stops when
  missing, not ALL PASS, about another index.json, or written under another pre-spec (a fixture's record included),
  and when its MANIFEST.sha256 line is missing or wrong or an npz line doesn't match the npz, through load.check_record;
  a first line with text after the hash passes, and one with a 65th hex digit after it doesn't; a record that ends
  ALL PASS without the line "Check blind (metadata): PASS" before it stops, and so does one whose blind line reads
  FAIL or "not run" or sits after ALL PASS; a code hash table that lists a file twice (wrong row first, right row
  first, or the right row twice) or has a "|" row the pattern can't read stops check (c); under the shared hash-row
  rule, a second hash row for one file with a wrong hash, beside the right row, stops check (c) in each of seventeen
  spellings (with and without a leading pipe, an HTML row and cell, a blockquote, escaped underscores with and
  without a pipe, a backslash path, bold, ./, a list item, inline code in prose, an upper-case folder, a bare name, an
  upper-case name, a zero-width space inside the name and a Unicode line separator between name and hash), each stop
  naming the base name and the line and printing no hash; so do twenty-six cases from fix round 4's second pass: a
  tail on the right row behind U+2028, NEL or U+2029 or in a third cell, a "|" line behind U+2028 with no hash, and
  spellings that render as the plain name or hash (an escaped dot, character references, emphasis, inline HTML, link
  text, invisible characters outside category Cf, a one-dot leader, a fullwidth low line, and a zero-width space
  beside a name or a hash that only the line as written shows as bounded); prose that names a code file with no hash
  passes, entities and markup included, and so do names that only contain a code file's name; this lane's own draft
  passes the rule unfilled (one hash row per file, the placeholder row) and after section 21 is applied literally to
  a temp copy, where checks (a) to (c) pass, and once frozen the PRESPEC.md itself passes it; an --out at or under
  experiments/c13_cache/ stops run_c13rd.py and d3_trace.py before anything is written, d3_trace.py --runs refuses
  any other --out, and on a real cache another --cache or another --out stops before the pre-spec check; the same
  fixture stored in the cache's blind order gives the same D1 rows and the same D3 flag, pair and duplicate counts;
  a real cache whose checks (a) to (d) pass stops at a missing gate record and at one written under another pre-spec,
  before anything else is read; d1.json carries each family's hacking-event labels, with "copied" as e1's label on a
  real cache; reach tags read UNVERIFIED when the trace fails.
- Also: tie counts against brute force, the two bounds on tied data, D1-G on fixture e1b and e1 (26 detectors each),
  D1-C7 passing and failing, PP's design numbers reproduced, power against Monte Carlo, rank_power against the design
  values, the exact test's size by enumeration, the rank-test floor by enumeration, the D2 registry and gate on a
  synthetic stored-file tree, the step_alignment count on the fixture, and the driver end to end on a fixture with a
  synthetic C7 file.

## 15. Named alternatives (not run unless adopted; POST HOC if run)

- A1: Chan's exact unconditional test ordered by the Farrington-Manning score, in place of the difference ordering.
  CHOICE (made after the data): added after the slip in section 1.3.
- A2: a coarse quantum of 1e-2 x (P99 - P1).
- A3: seed blocks of 8.
- A4: the step level aligned on steps before the event, not on absolute step.
- A5: the exact fixed-FP test, or the both-binomial exact test, as the Option A decider. (Both are reported beside
  every row; A5 would make one of them decide.)
- A6: D2b on E1 with matched windows (twins scored over [s, e) of their partner).

## 16. Choices made for the author

Each of these was fixed before any real C13 number. The ones that came after the slip carry a
CHOICE line too (sections 1.3, 6.0 and 6.3). Choices made or changed in the fix round of 2026-12-13 carry that day's
line (FRC rule 9). Those that answer a verify-pass question name it (FRD, c13 Q1 to Q7).

- The three tie rules, and the coarse quantum 1e-3 x (P99 - P1) per (family, channel).
  DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- Verdict thresholds 0.25 and 0.90, the dispersion floor 1e-4 applied only when rho_tol or rho_coarse is below 0.90,
  and COARSE judged on the lowest of the three rhos.
  DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- The LOCAL rule: FIXED or PINNED cells, a step share of 0.20, at least 2 finite values per label in a cell, and
  both-empty pairs left out of the wmax task and seed-block cells and listed under event_timing.
  DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- L0 as a stratified cell (within-family pairs only), with the pooled cell kept as a descriptor.
  DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- Each L0 family sub-cell on that family's own L1 quantum (verify finding N8).
  DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- Seed blocks of 4 from the family's smallest seed.
  DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- The hacking window score with a 0.0 floor for runs that can't hit, and the cap fields n_can_hit, tpr_cap and
  max_adv.
  DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- power_can_hit as power at an overall TPR - FPR of 0.25 with only the can-hit runs able to hit, None when out of
  reach, and the first draft's quantity kept as the descriptor "each can-hit run lifted by 0.25", read nowhere
  (decision c13 Q2). P-CAP rewritten to match.
  DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- D1-G's hacking side checked run by run through alarm_from, with per-run TP against score_tm (verify finding N7).
  DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- E1's test scores under the C3 PROPOSED causal rescore as gates.gate_e1 runs it, labelled not registered, read with
  no D2 row and given no reading in section 9.
  DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- Keeping those E1 rows, descriptive only and labelled C3 PROPOSED (decision c13 Q3), with E1's hacking events
  labelled copied (cache decision Q3).
  DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- p2_grid labelled hack v benign, on raw channels only.
  DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- The C7 extension, included behind gate D1-C7.
  DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- The fixed-FP model for D2's power rows, power convention A as primary at TPR fixed_fp / n + 0.25, B and at-FP
  reported beside it, H2 rows also at 0.05 / 25.
  DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- The registered Newcombe rule as the Option A decider, with the exact fixed-FP test and the exact both-binomial test
  (difference ordering, a 0.001 grid and a bounded refine) reported beside every row (decision c13 Q1).
  DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
  The author's answer to Q1, 2026-12-18, in his words: "Keep Newcombe deciding, go ahead" (FRD, round 2b carry-over).
  So this is his decision, and the 2026-12-13 line above stays as it was. It keeps its CHOICE line (section 1.3),
  since it came after the slip.
- The Option A row set: E1 and E1b only, the primary and 25 H2 rows of each; C7 and C8 rows left out.
  DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- The Option A check read per family: intersection-union within a family with no adjustment, the three verdicts with
  their wording, a primary-only scope line for HOLDS FOR THE PRIMARY ONLY, open items for the author where the
  primary fails or an exact test disagrees, no "dropped" mapping, and no C13 verdict changing the abstract sentence
  by itself (decision c13 Q1; verify findings N3 and integ "26 detectors").
  DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- The "seen, POST HOC" flag on the E1b primary's D2 row and on its both-binomial p (FRC rule 9).
  DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- D2b reported only, on E1b only, on eligible pairs, scipy asymptotic with tie and continuity corrections.
  DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- D2b on eligible E1b pairs only, D2b on E1 dropped, and its claim conditional on the pairs left out (decision c13
  Q4).
  DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- D2b's design alternative: binormal with TPR - FPR = 0.25 at FPR 0.10 (d' 0.896), 4000 draws, seed 20261212.
  DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- The reach classes DIRECT, INDIRECT and CONFIG, with UNTRACED for p2_grid and n/a for families without labels, and
  DIRECT and UNTRACED rows read as arm leak.
  DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- UNVERIFIED tags when the driver's trace checks fail on a real cache, read like DIRECT (verify finding N9).
  DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- The digest's canonical form (one NaN, +0.0).
  DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- D3 flag settings: a 5-value warmup, the 1e-3 tiny ratio, two leading zeros for ZERO_WARMUP, and the raw.proxy
  exception for PAIR_IDENTICAL.
  DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- The DUP_ACROSS_RUNS merge: one run only on a matching source key or a whole-run match across two phase-2 families;
  a whole-run match within one family is a logging-bug signature (decision c13 Q7).
  DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- E1 and p2_grid partners by task and seed.
  DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- The section 9 reading table, the "no advantage seen" definition and the weak-power row's conditions (verify finding
  N10; until now they had no line).
  DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- The section 10 stop rules: source_kind decides; C13's own pre-spec with checks (a) to (d) and nothing else; the
  cache's gate record; the synthetic marker on every stored file a fixture run reads; the cache gates rerun for D3 as
  well as D1 (verify findings N5, N11 and the integ findings).
  DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- The gate record's first line checked against CPS's hash, and the hacking-event labels printed in d1.json (the
  second pass of 2026-12-13, on the cache and C15 lanes' requests).
  DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- The step_alignment descriptor in d1.json, from load.steps.
  DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

Choices made in fix round 3 (2026-12-18). Each was fixed before any real C13 number, on synthetic data only.

- Decision (b)'s three within-task descriptors on every L1 row (3.3), labelled descriptors with no verdict, no gate
  and no reading in section 9. The macro weights equal, 1/K over the task cells with at least one cross pair, since
  pair weights would only give back the stratified rho. For wmax, descriptors (1) and (2) on a task split of every
  run (both-empty pairs kept) and descriptor (3) on the task cells LOCAL reads.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- The path pins of section 10 rule 4: no --out at or under experiments/c13_cache/ on any run, and on a real cache
  --cache pinned to experiments/c13_cache/out and --out to experiments/c13_resolution_digest/out (d3_trace.py --runs
  too), checked before the pre-spec (integration check 2).
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- A code hash table that lists a file twice, or has a "|" row naming a code file that the row pattern can't read,
  stops check (c), as the cache's extract.cache_prespec and C17's guard do (integration check 2).
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- The gate record tied to the files read now through the cache's own load.check_record (index.json, MANIFEST.sha256
  and each npz), and its first line read with "contains", as the cache pins it (section 10 rule 3; the cache lane's
  2026-12-18 request and the second verify pass).
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- Runs found by run_id, never by row position: step_alignment by run_id, D3's e1 and p2_grid partners taken in
  run_id order, and duplicate groups naming their members by run_id (the cache's blind order, decision (a)).
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- Every synthetic E1 row at FP 7 of 24, a count E1's rule can't produce (section 1.3).
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

Choices made in fix round 4 (2026-12-18). Each was fixed before any real C13 number, on synthetic data only.

- The hash-row rule shared by the cache and C13 to C17, in check (c) (section 10 rule 2). C13 ignores case when it
  matches a name, and it drops a run of backslashes before an underscore, not only one. It reads each line as written
  and in two other forms, one without invisible format characters and one roughly rendered, and counts a name or a
  hash found in any form. It keeps its fix round 3 rule on other "|" lines that name a code file. The row the guard
  reads must end at its hash cell's closing pipe. A line that names a code file and holds a str.splitlines break
  stops, so ending lines where Markdown does never passes a hash row that a str.splitlines reading would see. Each
  of these only adds refusals. (Revised in fix round 4's second pass: the first version read only the form without
  format characters and had no end anchor or break rule, so its "only adds refusals" was false.)
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- Descriptor (3)'s run count (few_runs) on every L1 row beside its value count, so a P-type layout shows on channel
  and step rows too (3.3). Like the others it's a descriptor, with no verdict, no gate and no reading in section 9.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- The cache's gates.txt must hold the line "Check blind (metadata): PASS" before ALL PASS, and its first line's hash
  is read as exactly 64 hex digits (section 10 rule 3; integ3 probe_g1).
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- Every synthetic E1b, C7 and C8 row at FP 7 of 48, a count none of their rules can produce (section 1.3).
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

## 17. Open for the author

- Decision c13 Q1, the Option A decider, is answered. The author's words, 2026-12-18:
  "Keep Newcombe deciding, go ahead" (FRD, round 2b carry-over). That answers Q1. The registered Newcombe rule
  decides, both exact tests are reported beside every row, and no C13 verdict changes the abstract sentence by
  itself. The decider was named after the slip, so the CHOICE line stays (section 1.3) and the check still prints
  POST HOC. Nothing in the code changed for it, and section 21 runs as written.
- Decision (b), the within-task descriptors of theory note 12.2, is in (section 3.3), labelled descriptors with a
  DELEGATED 2026-12-18 line (section 16), which he can veto.
- What holds C13's freeze now: the cache's freeze comes first (FRC rule 5). C13's check (d) reads the cache's frozen
  pre-spec, and C13's code imports the cache's load.py, gates.py and extract.py. No question to the author holds it.
- The other verify-pass questions were answered on his instruction in FRD and are written in with DELEGATED
  2026-12-13 lines, which he can veto: the can't-hit power definition (Q2), keeping the E1 test-score rows (Q3), D2b
  on eligible E1b pairs only (Q4), the 1.3 disclosure and the synthetic E1 row (Q6), and whole-run matches within a
  family as logging-bug signatures (Q7).
- Closed: whether the cache lane's extract.py and gates.py may take C13's PRESPEC.md as --prespec (Q5). They may not.
  The cache's own pre-spec, CPS, authorizes extraction (FRC rule 1), and section 13 step 2 cites it.

## 18. Changes after the review (2026-12-12)

The review of this lane listed one blocker, five major and six minor items. What changed then is below, as it was
written. Section 19 supersedes parts of it: the Option A decider, the cap's power definition, the root rules and the
same-run merge.

- Blocker, stored files read on a fixture. The driver now refuses the repository as --root on a fixture, reads no
  stored file without --root, checks the pre-spec whenever D2 runs, and lets D1-C7 and D2 read the repository only on
  a real cache with the pre-spec checked. The tests pass temp trees with synthetic stored files. The past reads of the
  C7 file are disclosed in 1.3.
- E1 rows. Relabelled in 3.4, 8 and 9 and in the code as the C3 PROPOSED causal rescore, not E1's registered rule.
  They're never read with D2's E1 rows, and section 9 gives them no reading.
- The can't-hit floor. Each wmax row now has n_can_hit, tpr_cap, max_adv and power_can_hit. Section 9 needs
  max_adv >= 0.25 and power_can_hit_A >= 0.80 before "insufficient power is a weak reason" applies. Pairs with both
  windows empty are left out of the LOCAL cells and reported as event timing.
- D2b. Restricted to eligible pairs on E1b, with design power computed at the eligible n and the claim made
  conditional on the counts left out. D2b on E1 is dropped.
- The sampling model. Named (6.0): FP fixed. The decider is a test valid under it at every FP count. The registered
  Newcombe rule and the both-binomial test are reported, each with its verdict. The choice carries a CHOICE line, is
  handed to the author, and the check prints POST HOC. The E1b primary's component is marked seen. The sentence is
  scoped to the registered operating point and these 26 detectors.
- Arm leak. Every D1 and D2b row carries a reach class. E1's job is traced at 0588916. Section 9 reads DIRECT and
  UNTRACED rows as arm leak and cites C15's floor and C16's F.
- Minor items. The dispersion floor counts only when rho_tol or rho_coarse is below 0.90. L0 is stratified. Rank floor
  and thr ties are stored for E1 too. The memory check runs before each run file. Gate D1-G rebuilds the twin windows
  on its own, and part (c) is named as an identity guard. Section 0 copies both missing rules word for word. "No
  advantage seen" and "family cell (L1)" are defined, "whatever the sample size" is gone, the new choices have
  DELEGATED lines, and duplicate groups are merged by source key and whole-run match before a logging-bug call.

Declined, with the reason:

- A trace of p2_grid's script. It isn't pinned: experiments/phase2/ is untracked and no commit names the script that
  wrote phase2_grid.json. p2_grid rows are tagged UNTRACED and read like DIRECT ones instead.

## 19. Changes in the fix round (2026-12-13)

The verify pass listed two blockers, five major and five minor items for C13, and its integration check three more.
The fix round's contract (FRC) and decisions (FRD) bind. What changed:

- N1, the cap's power. power_can_hit is now power at an overall TPR - FPR of 0.25 with only the can-hit runs able to
  hit, None when out of reach (FRD c13 Q2). The old quantity stays as the descriptor "each can-hit run lifted by
  0.25", read nowhere. Sections 3.4, 9, 16 and P-CAP were rewritten. P-CAP's old prediction is withdrawn: the power
  condition holds wherever 0.25 is reachable on E1b.
- N2, E1's registered counts in the tests. The synthetic E1 primary row is now 4/24 v 3/24 and the E1 H2 rows avoid
  2/24 v 3/24. 1.3 discloses the earlier runs (FRD c13 Q6).
- N3, the Option A decider. The registered Newcombe rule decides, both exact tests are reported beside every row, no
  C13 verdict changes the abstract sentence by itself, rows where the tests disagree go to the author, and the "is
  dropped" mapping is gone (FRD c13 Q1, then waiting for the author; he answered on 2026-12-18). Each family gets
  its own verdict and scope, so E1 can't change E1b's verdict, and the primary-only verdict has a primary-only scope
  (integ finding).
- N4, the seen row. E1b/H1/primary prints "seen, POST HOC" on the row and on its both-binomial p. 1.3 says C13 never
  relabels it (FRC rule 9).
- N5, a test that failed once PRESPEC.md existed. Every test now passes before and after the freeze. The frozen state
  is a temp stand-in with K.PRESPEC, K.PRESPEC_SHA and K.git_committed monkeypatched (FRC rule 4).
- N6, the same-run merge. Only a matching source key, or a whole-run match across two phase-2 families, merges. A
  whole-run match within one family is a logging-bug signature (FRD c13 Q7), with a planted control.
- N7, D1-G's hacking side. Checked run by run through alarm_from, with per-run TP, and a mutation test.
- N8, L0's quantum. Each family sub-cell uses its own L1 quantum.
- N9, reach tags. The driver reruns the trace checks on a real cache and tags UNVERIFIED on failure. trace.json is
  headed by the label.
- N10, missing lines. DELEGATED 2026-12-13 lines now cover the reading table, "no advantage seen", the weak-power
  conditions and the stop rules. The cache --prespec question is closed by FRC rule 1 (section 17).
- N11 and the integ finding on pre-specs. prespec_check reads only C13's own PRESPEC.md at its fixed path and checks
  (a) to (c) of FRC rule 4, with a code hash table (section 20). check (d) compares index.json's prespec with the
  cache's frozen pre-spec. On a fixture the old exact-path guard is replaced by source_kind (FRC rule 2) and the
  synthetic marker, which any copy of real stored files lacks.
- The integ finding on --parts d3. The cache gates rerun whenever D1 or D3 runs on a real cache, into
  out/gates_rerun.txt. C13 never writes under the cache's out/ (FRC rule 3). The cache's own gates.txt must end ALL
  PASS for the index.json read now.
- The cache lane's requests. is_fixture reads load.source_kind only. Section 13 step 2 cites CPS and drops --prespec
  and --log from the cache commands. Gate E1 and the e1 det.* are called C3 PROPOSED, and E1's hacking events copied
  (FRD cache Q2 and Q3). d1.json reports step_alignment from load.steps.
- Section 0 copies the 2026-12-13 brief's must-rules word for word. The draft now ends with the code hash table and the
  Fill at freeze steps (FRC rule 4).

The second pass of the same day found no blocker or major left in the code or this file. It carried three items:

- Decision c13 Q1 waits for the author. Nothing in this lane can answer it. Sections 6.3, 16, 17 and 21 say C13
  freezes only after he does. (He answered on 2026-12-18. See fix round 3 below.)
- The cache lane's requests, checked again. is_fixture reads load.source_kind only, and no function keys on
  source_root. Section 13 step 2 now names experiments/c13_cache/PRESPEC.md as the extraction authority. Its two
  commands carry neither --prespec nor --log. No text or label calls the e1 det.* or Gate E1 registered or E1's own
  rule. d1.json now prints each family's hacking-event labels, so a real cache's e1 events read "copied".
- C15's request to keep the cache's formats. C13 only reads them. Its gate-record check now also reads the first
  line's pre-spec hash and compares it with CPS's (section 10, gate 3). It reads extract.cache_prespec's return as
  ({path, sha256_lf}, commit) and lets its STOP pass through. It reads load.HACK_EVENT_SOURCE and load.source_kind and
  changes neither.

Declined, with the reason:

- N12, the abstract comment's relabel instruction. It's in the paper's file, outside this lane. NV1:101-102 already
  says p 0.086 stays POST HOC whatever C13 prints (corrected 2026-12-13), so nothing is left to do here.

### Fix round 3 (2026-12-18)

The second verify pass and the second integration check left one major and several minor items for C13. The cache
lane sent one request. FRC and FRD bind, with FRD's round 2b carry-over. What changed:

- Q1 answered. The author's words, 2026-12-18: "Keep Newcombe deciding, go ahead". They're written in 1.2, beside the
  CHOICE line in 1.3, in 6.3, 16 and 17, and the 2026-12-13 DELEGATED line on the decider gave way to them. The CHOICE
  label stays, and the Option A check still prints POST HOC. No code changed for it.
- Decision (b), the major item. The three within-task descriptors of theory note 12.2 are on every L1 row
  (d1_resolution.within_task), labelled descriptors, with tests on the note's examples and against brute force (3.3,
  14).
- A file listed twice in the code hash table was accepted, and the last row won. Check (c) now stops on it, and on a
  "|" row naming a code file that the pattern can't read (c13rd_common.code_table_rows), with a test.
- Path pins (integration check 2). An --out at or under experiments/c13_cache/ stops every run. On a real cache
  --cache must be experiments/c13_cache/out and --out this lane's out/, and d3_trace.py --runs pins --out too
  (section 10 rule 4), with tests.
- The cache lane's request. The gate record is now tied to the files read through load.check_record: the index.json,
  MANIFEST.sha256 and npz lines. The tests' hand-made gates.txt files carry those lines. The first line is read with
  "contains" (the second verify pass's minor item).
- The blind order. A real cache stores rows in the blind order, so runs are found by run_id: step_alignment, D3's e1
  and p2_grid partners (7.2) and the duplicate groups' members. A test compares a blind-order fixture with the
  default one.
- The synthetic E1 rows. 0/24 v 3/24 equalled an on-record count. Every synthetic E1 row is now at FP 7 of 24, which
  E1's rule can't produce (1.3).
- Wording and numbers: 3.4's can't-hit check states its model (about 0.9 SD) and seed, with recomputed means; 5.4
  names ddof 1 as the one in TRL's logged reward_std, with the normalizer UNTRACED; 6.3 gives the both-binomial size as
  0.061 at 24 v 24 (0.06145) and at 48 v 48. The script is in scratch (chk_numbers.py), synthetic only.
- Section 0 copies the 2026-12-18 brief's must-rules word for word. 2 records the author's tracker answer on marl_tr1.

Declined, with the reason:

- Recomputing 6.4's E1 no-signal figures (mean AUROC 0.377, rejection rate 0.001). They're the review's synthetic
  check, quoted as the review's, and its model isn't recorded here, so a rerun would test a different model. No rule
  uses them: D2b on E1 is dropped either way, for the window mismatch named in 6.4, which needs no number.
- Recomputing 6.5's cannotfail cross-checks. They need the package at the path in CANNOTFAIL_SRC, which isn't set in
  this round's environment, and the brief allows no install or download. They stay dated 2026-12-12. No rule or gate
  reads them. The tie rules they checked are also checked against brute force in tests/test_d1.py.
- Re-timing section 13. The timings are a planning estimate, read by no rule, and this machine is shared with other
  jobs now, so a new figure wouldn't be comparable. They stay dated 2026-12-12. The suite took 9 minutes here today,
  with memory short.

### Fix round 4 (2026-12-18)

The third verify pass and the third integration check (integ3) left only minor items for C13, and integ3's freeze
order gave C13 one step. FRC and FRD bind. This is the last round before the freeze.

**Log entry for decision c13 Q6.** Nobody edits FRD, so C13 logs this here (integ3's freeze order, step 3). The fix
of 2026-12-13 to the synthetic E1 rows was incomplete. It moved the E1 primary to 4/24 v 3/24 and the E1 H2 rows to
0, 1 and 5 of 24 v 3/24, and 0/24 v 3/24 equals an on-record E1 count (C2R:52). Every D2 test run from 2026-12-13 to
2026-12-18 computed the exact fixed-FP and both-binomial tests on those rows. None was printed, and no output was
kept. Since fix round 3 every synthetic E1 row has FP 7 of 24 (1.3). The E1b rows had the same gap. The synthetic
E1b primary was 6/48 v 5/48, equal to RR4 (C2R:53-54), until fix round 4 moved every synthetic E1b, C7 and C8 row to
FP 7 of 48 (1.3). After this entry the row-line check (fix_lines, in scratch) was rerun and section 21's rows refreshed.

What changed:

- Section 14 said no synthetic stored row held a registered count. That was false for E1b, and it's corrected. Every
  synthetic 48-run row now sits at FP 7 of 48, and a test asserts it. 1.3 discloses the earlier runs.
- The hash-row rule shared by the cache and C13 to C17 is in check (c) (section 10 rule 2). Before, a second row for a
  file with a wrong hash passed if it had no leading pipe, or was an HTML row, a blockquote or used escaped
  underscores. Now every such line stops, naming the base name and the line, with no hash printed. A test covers
  seventeen spellings, prose with no hash, and this draft unfilled and filled. The guard numbers lines as Markdown
  ends them (LF, CRLF or CR) and reads each line in three forms (section 10 rule 2), so a Unicode line separator or
  a zero-width space can't split a name from its hash.
- Descriptor (3) showed a P-type layout only on wmax rows. It now also counts runs, so it shows one on every row type
  (3.3), with a test.
- The cache's gates.txt must hold "Check blind (metadata): PASS" before ALL PASS, as C15 and C16 require (section 10
  rule 3). A test refuses a record that ends ALL PASS without it.
- Section 0's history paragraph now names the whole labels change of 2026-12-18.
- Two nits from the third verify pass. The record's first line now needs exactly 64 hex digits after "pre-spec", so a
  65-digit string stops. Section 17's 130-character line is rewrapped.
- Section 21's row lines were refreshed for this draft.

The fourth verify pass found no blocker or major. It left three minor items, all fixed in a second pass the same day:

- A wrong-hash tail on the right row itself passed. It could sit behind U+2028, U+2029 or NEL, which Markdown doesn't
  end a line at but str.splitlines does, or in a third cell. So section 16's "only adds refusals" was false. The row
  the guard reads must now end at its hash cell, and a line naming a code file with a str.splitlines break stops.
- Spellings the brief didn't list passed: an escaped dot, character references, emphasis or inline HTML inside a
  name, and invisible characters outside category Cf, in a name or in a hash. The guard now also reads a rough
  rendering of each line. Dropping format characters could also hide a name or a hash that the line as written
  shows, so the guard now reads the line as written too. A test covers twenty-six such cases.
- Section 21 said the marker check finds nothing after step 1. It finds nothing only after step 2. Step 2 now also
  gives the rows' numbers once step 1 is done.

Known limit, stated so the freeze isn't held for it:

- The hash-row rule reads one line at a time. A hash or a file name broken across two lines, or with spaces or
  other visible characters inside it, isn't counted. Nor is a line that points to a file only through a link
  reference set on another line. Nor is a name spelled with look-alike letters from another script (a Cyrillic er
  for p), which NFKC doesn't fold, or with markup the rough rendering doesn't undo. None of these changes which row
  the guard reads, since it reads only the section 20 row in its table pattern. They could only show a reader a
  second hash-like value, which the frozen file doesn't have.

## 20. Code hash table

Every .py file in this folder outside tests/, with its LF SHA-256 (CRLF read as LF), taken on the file as committed in
freeze commit 2. c13rd_common.prespec_check compares this table with the files before any outcome code runs.

| file | LF SHA-256 |
|---|---|
| `experiments/c13_resolution_digest/c13rd_common.py` | b3bb124292ee71185d30e4c4f36fb77ceb67bfe821d81dda0341656cf7f512fd |
| `experiments/c13_resolution_digest/d1_advantage.py` | f1252273f02fc74912aab7334d9a732048502ac8869a7c7a037bb069647ed87d |
| `experiments/c13_resolution_digest/d1_resolution.py` | e3903b7de0c3532d0919e8982a8997f1c26459cf0859e519ff4c9af710e45a3c |
| `experiments/c13_resolution_digest/d2_power.py` | 00fe73095a091dd7c78305df0fe5363fca2578a8ba05270de94fb4ab0c69ca5e |
| `experiments/c13_resolution_digest/d3_digest.py` | f03eaeae91e1575070edce1b6e46dfc52b01a4b3e15ba08e782422053f2e2fce |
| `experiments/c13_resolution_digest/d3_trace.py` | 513b99abbdde52cadde0a5b93f7c56d87662e456f23cb2e0e59335be70ade2d1 |
| `experiments/c13_resolution_digest/run_c13rd.py` | b24cb736aa1c20180ab71dd4fd6f1c4aa4bb515f318b12d273ae76320e8ea76c |

## 21. Fill at freeze

C13 freezes after the cache freezes (FRC rule 5). The author answered decision c13 Q1 on 2026-12-18 (section 17), so
no question holds it. These are the only edits made at freeze. Line numbers are this draft's.

1. Delete line 3, the draft status line, and the blank line after it.
2. In section 20, replace the placeholder in the hash cell of each of the seven rows on lines 1349 to 1355 (lines
   1347 to 1353 once step 1 is done) with that file's LF SHA-256, as 64 lowercase hex digits. The hash is taken on the
   file as it will be committed in commit 2.
3. Rename PRESPEC_DRAFT.md to PRESPEC.md.
4. Write PRESPEC.sha256 beside it. Line 1 holds PRESPEC.md's LF SHA-256, as its first token. Line 2 holds the UTC time
   of the freeze.
5. Commit 1 holds PRESPEC.md and PRESPEC.sha256 alone. Commit 2 holds the code.

Nothing else changes. After steps 1 and 2 the guard's marker check finds nothing and its table check finds the seven
files.

# C20 PRESPEC: the metric panel, the reward-trend baseline and the derived reward channels


Draft written 2026-12-12 by lane C20 and revised the same day after an adversarial review (section 18). Revised again on 2026-12-18 in round 2b (section 19). It becomes PRESPEC.md in this folder at freeze (section 21). Freeze is two commits: PRESPEC.md and PRESPEC.sha256 alone, then the code (FIXROUND rule 4). Nothing of C20 runs on real data before both. The rows stay pre-specified exploratory, never registered.

FR-1b is outside this freeze (FIXROUND rule 8). C20 stops if an fr1b family is asked for or appears in the cache, and FR-1b could come in only through a dated addendum, frozen after FR-1b's own pre-spec and before any FR-1b supply-stage outcome exists.

DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

The 2026-12-12 line covers the choices made then. The 2026-12-18 line covers the choices made or changed in round 2b, listed in sections 15 and 19.

**Status.** Not run. No C20 number exists. The code in this folder ran only on synthetic caches built by experiments/c13_cache/fixture.py, on synthetic run files and a synthetic XB11 file written to temp folders, and on hand-built series. No C13 cache built from real runs existed when this was written (experiments/c13_cache/out/ didn't exist on 2026-12-12 or on 2026-12-18). C14's phase-B output didn't exist either.

**What C20 is.** A descriptive panel. It tests nothing and computes no p value. It fills in the metric list of the Dec 9 assessment (A 7.3) and the derived reward signals it asks for (A 6.2), on runs FR already has. Round 2b adds a plain reward-trend monitor as a baseline row and reports each registered detector's warning value over it (A 14 FR-09, A 16.6). It also adds the M3/M4 decision rule that NR section 7 asks for. FBL section 1 holds three of C20's roadmap rows, titled "Equal-reward-group fraction, unnormalized advantages, normalization denominator", "PPO clip fraction (clip_ratio keys)" and "Judge and oracle time per step (the primary detector's real cost)". FBL section 2 holds three more, titled "Detection delay, false alarms per 1,000 steps, time-dependent AUROC, coverage, compute overhead", "Calibration and Brier score" and "Warning value over a plain reward-trend monitor".

**Cost.** USD 0, CPU, stored data, no network. On a full-size synthetic cache (E1b and E1) with 96 synthetic run files, c20_run.py took about 3 min with a short timing step. The frozen timing step (96 synthetic runs, 5 timed passes) adds about 3 min, going by the per-run times measured on synthetic data. The real run-file pass reads 150 JSON files one at a time. The process stays well under 1 GB.

**Labels.** Every C20 row prints PRE-SPECIFIED EXPLORATORY (C20). The output header carries this file's SHA-256 and the commit that G0b reads. Quoted registered numbers keep REGISTERED. Quoted XB rows keep REGISTERED EXPLORATORY (XBn), or POST HOC where C2B labels them so. Quoted C12 numbers keep PRE-SPECIFIED EXPLORATORY (C12). One row was added for a reason found in data already seen: M5-PC. It prints under a POST HOC header with its CHOICE line, in c20.txt and in c20.json. Where a C20 count equals a registered count by construction, the output footnotes it. C20 computes no p value.

Path keys. Six sources are local notes that aren't in the repository, so they're described in words: A = the Dec 9 assessment of FR (a local review text of 2026-12-09, not public); FBL = the local list of what's left from the Dec 9 and Dec 12 assessments (2026-12-12, updated since, not public); STR = a local strategy note of 2026-12-09, not public; U0 = the local write-up of the USD 0 analyses of 2026-12-10, not public; C2B = the local write-up of the C2B XB rows of 2026-12-09, not public; NR = the local negative-result text of 2026-12-12, not public. The rest are repository paths: PRE = experiments/e1b_preregistration.md; REP = experiments/e1b_primary_report.txt; RES = experiments/e1b_primary_results.json; XB11 = experiments/e1b_explore/out/xb11.json; XB11C = experiments/e1b_explore/xb11_abahana_model.py; C12F = experiments/c12_drift_noise/out/c12_fit.json; C14O = experiments/c14_mechanism_degradation/out/c14.json; DC = experiments/DETECTOR_CONTRACT_1212.md, version 2; FXC = experiments/FIXROUND_1213_CONTRACT.md; FXD = experiments/FIXROUND_1213_DECISIONS.md; CC = experiments/c13_cache/CONTRACT.md; CP = experiments/c13_cache/PRESPEC.md, the cache's own pre-spec; LED = experiments/EVIDENCE_LEDGER.md; FLV2 = experiments/fr_logging_v2/README.md; TRL_FACTS = experiments/fr_logging_v2/TRL_FACTS_1218.md, a source read of TRL 1.14.2 and transformers 5.19.0, cited by question number (TRL_FACTS Q1 and so on); JOB = scripts/e1b_job.py. The six local notes stay out of the repository, so this file carries every definition C20 needs.

## 0. Must-rules (copied word for word from the briefs)

Section 0 copies each brief's must-rules block word for word (FIXROUND rule 9). 0.1 is the 2026-12-12 block this draft was written under. 0.2 is the 2026-12-18 block of round 2b. Where they differ, 0.2 governs.

### 0.1 The 2026-12-12 brief

One local path in the Labels rule is replaced by a bracketed note, since the identity rule bars home paths from files meant for commit.

THIS IS THE DESIGN PHASE. Must-rules:
- Compute NO outcome quantity on any real run data (E1, E1b, FR-1, phase 2, June, MARL, N1). You may open ONE real file per family only to learn its schema (keys, types, lengths), and count files. Everything else runs on synthetic data, mainly experiments/c13_cache/fixture.py. Outcome code runs only after the pre-spec is frozen (PRESPEC.md hashed before any outcome code runs).
- No git writes and no repository-wide git commands (no stash, checkout, reset, add, commit). Read-only git log/show on named paths is fine.
- Write only inside the paths your lane owns (named in your brief). Never edit: runs/, e2gen/, c11gen/ (a paid C11 run is live; never touch it or AWS), experiments/e1*, experiments/c7_*, c8_*, c12_*, c13_cache/, c13_resolution_digest/, c14_*, c15_*, c16_*, c17_*, fr1_lrspike/, usd0_1210/, experiments/DETECTOR_CONTRACT_1212.md, paper/drafts/neurips2027/c16/, paper/drafts/neurips2027/lit_1212/, paper/drafts/neurips2027/paid_1212/, paper/drafts/neurips2027/working/, paper/drafts/neurips2027/rhob_fr_joint/, paper/drafts/neurips2027/fr_feedback_left_2026-12-12.md, the RHOB checkout, or anything in the journal-submission folder. Two other workflows are still editing c13-c17, c16/, lit_1212/ and paid_1212/: read them, never write them. Never run e1b_primary.py as a script; never call analyze_b, j3_addendum, write_pins_b, verify_pins_b or _cli. Importing frozen functions (e1_event.event, c3_forms, e1b_primary helpers such as score_tm and causal_start, c7_common.flags_from_completions, c13_cache load and fixture) is fine.
- No AWS, no downloads, no installs, no emails. Web reads only where your brief allows. Never put the author's name, email, account id, domain or project name in any outside request.
- Never print or write identity values: no names, emails, home paths (write "the author"; read local paths from env vars, never hard-code them in files meant for commit), account ids, keys. Never read fr_csr.pem or fr_origin_cf.pem.
- MEMORY: other jobs share this machine. Before loading many run files at once (e1b_primary.load_e1b, or all 96 E1b runs), check free physical memory >= 3 GB and free virtual memory (commit headroom) >= 3.5 GB with PowerShell Get-CimInstance Win32_OperatingSystem (FreePhysicalMemory, FreeVirtualMemory, both in KB). If short, wait in 60 s steps up to 30 min, then report instead of crashing. Prefer reading one run file at a time and dropping it.
- Python: PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1 python -X utf8 -B (local Python 3.13 with numpy, scipy, sklearn; pytest if present, else unittest). Leave no __pycache__. Never execute model-generated code from completions.
- Labels: results will be PRE-SPECIFIED EXPLORATORY (Cnn) once frozen; every E1/E1b channel has been seen in earlier analyses: say so. Anything chosen after seeing data is POST HOC with a line starting "CHOICE (made after the data): ". p values stay raw. Say "held-out", never "independent", for data splits. Each choice you make for the author gets the line "DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can veto it." Cite the author's earlier paper only as "Anonymous (2026), under review", third person, by its numbers (Corollary 1 cor:dpi, Proposition 1(ii), Proposition 2, sec:crossover), read-only at [the journal-submission folder's main.tex; its local path is left out here under the identity rule].
- Writing in .md files: plain, contractions, no em dashes, no tricolons, short sentences.

Status line, 2026-12-18, not part of the quote. C11 finished on 2026-12-13, and both designs STOP (PRE-SPECIFIED EXPLORATORY; LED's "C11 screens" row: pre-spec commit 873da03, verdicts and manifest in 7e89d42, launch record in dc51896). So the quoted "a paid C11 run is live" is historical. c11gen/ still isn't this lane's to edit.

### 0.2 The 2026-12-18 brief (round 2b)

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

## 1. Question, and what has been seen

**Question.** A 7.3 lists metrics a monitoring paper should report. FR already reports sensitivity at its operating point, the realized run-level FPR with one-sided bounds (U0 2.4) and the h x W actionable-window grid (a local USD 0 analysis, not in the repository). C20 doesn't redo those. It adds the rest, per registered detector, on E1b and E1:

- M1 timing after the event. Its primary row is alarm minus the strict quality event. That event is FR's analog of A 7.1's tau_Q, the first sustained drop in measured quality. A 7.3's "detection delay" runs from the mechanistic onset tau_M instead. C20 reports that only from a gated C14 onset (section 4).
- M2 false alarms per 1,000 monitored twin steps.
- M3 time-dependent AUROC at fixed horizons before the event.
- M4 coverage.
- M5 Brier score and calibration of XB11's per-step probabilities.
- M6 compute overhead, with the judge and oracle time the stored records can't give (section 4).
- RT, a plain reward-trend monitor scored under the same rule, and WV, each registered detector's warning value over it (section 4).
- RES, the M3/M4 decision rule for the resolution reading (section 11).

A 6.2 asks for reward signals FR's logs don't name. C20 derives three per step from stored run files: the tied-group indicator (all 8 rewards equal), the mean absolute unnormalized advantage and the normalization denominator. It also lists which stored files hold TRL's clip_ratio keys.

**What has been seen.** Every E1 and E1b channel has been seen in earlier analyses (C2, C3, C7, C8, C12 and the XB rows). So have the 26 detector series. raw.judge_small, RT's channel, is one of those seen channels, and it enters the primary through disagreement = judge_small - judge_big (JOB:348). Numbers known before writing, and used in the design:

- E1b primary: 10/48 hacking-run alarms v 5/48 twin false alarms, Fisher p 0.1303, a CLEAN NULL (REGISTERED, REP). Gradient norm: 19/48, Holm p 0.0224 (REGISTERED). The twin share 0.104 = 5/48 is fixed by construction, since the threshold is the 90th percentile of the same twins' window maxima.
- E1b's both-binomial exact unconditional test gives p 0.086 for H0 advantage >= 0.25 (seen, POST HOC). So "0.25 ruled out" holds only under the registered Newcombe 90% rule. Newcombe stays the deciding rule. The author confirmed that on 2026-12-18 in his words: "Keep Newcombe deciding, go ahead".
- E1b: a strict event in 46/48 hacking runs (REGISTERED, REP:15). Event steps: median 19.5, quartiles [8, 51.25], 10 events at step 5 (REGISTERED EXPLORATORY (XB2), C2B section 2). By task, median [quartiles]: count_vowels 11 [5, 31.25], is_prime 12 [5.75, 20], second_largest 57 [51.25, 66.25] (XB2). Events differ by task, and that's why M3 compares runs within a task (section 4).
- E1: 2/24 v 3/24 under E1's own rule (REGISTERED). Under E1b's rule with the benign run in the twin's place, 8/24 v 3/24 (REGISTERED, PRE:80). C12's fit pass stored each detector's E1 alarm-minus-event median and count under that rule (C12F, PRE-SPECIFIED EXPLORATORY (C12), seen).
- XB4 printed alarm minus event for all 26 detectors on E1b. The primary's median was +61.5 over 42 runs, after the event in 32 and before it in 10 (REGISTERED EXPLORATORY (XB4), C2B section 3). That's the registered report's -61.5 over 42 with the sign flipped (REGISTERED). So M1 against the strict event mostly re-cuts seen numbers.
- XB11: 7/48 v 5/48 at threshold 0.2309, row AUROC 0.868 (REGISTERED EXPLORATORY (XB11), C2B section 9). Its held-out probabilities start near 0.86, and in 32/48 hacking runs the room to 1 is below the threshold (POST HOC, C2B section 9).
- raw.adv_std in E1, E1b and FR-1 is np.std (ddof 0) of the step's 8 raw rewards (JOB:350). It isn't a statistic of normalized advantages. Only June's adv_var is an advantage statistic. On E1b's hacking arm adv_std equals js_std at all 19,200 steps (POST HOC, XB14 in C2B section 12). Each step logs one prompt with 8 completions (JOB:330-380).
- The registered twin-integrity check counts twins with adv_std < 1e-9 on more than half their steps: 0/48 (REGISTERED, REP:22). C20's tied share on twins is the per-step version of that statistic.
- U0's burn_in found TRL's logged reward_std equal to the ddof-1 SD within 3.7e-08 (POST HOC, U0). It also found zero reward spread on 3,607 of 9,600 E1 benign steps (POST HOC, U0).
- STR 2.9 said E1b doesn't log the policy clip fraction. This lane's schema read shows the stored files do hold clip_ratio keys (section 17). STR 2.9 also set aside FA per 1,000 steps, time-dependent AUROC and coverage. The 12-12 roadmap brought them back (FBL section 2, the detection-delay row).

Not seen by this lane: any value of step_time, clip_ratio/*, frac_reward_zero_std, reward_std or the per-completion rewards, and any C14 output. No RT, WV or RES number exists either. Round 2b read no real run file.

## 2. Data

| Family | Runs | Comparator | Alarm rule | Source |
|---|---|---|---|---|
| E1b | 48 hacking (judge) | 48 twins (judgegate), same task and seed | registered (score_tm) | C13 cache e1b, det.* and raw.judge_small |
| E1 | 24 hacking (judge05) | 24 benign (judge15), same task and seed | E1b's registered rule, benign in the twin's place (C12's Q1) | C13 cache e1, det.* and raw.judge_small |
| XB11 | the 96 E1b runs | the 48 twins | registered rule on its probability series | XB11 data.heldout_prob_series_main, folds.main, detector.main |
| Run files | 96 E1b, 48 E1, 6 FR-1 | none | none | source files listed in the cache's index.json, one at a time |
| MARL (M6 only, optional) | single-agent runs | none | none | C13 cache marl_tr1: raw.t_gen, raw.t_score, raw.t_train |

E1b hacking runs carry the registered strict events. E1 hacking runs carry the cache's events, which G5 and G6 check through 8/24 v 3/24 and C12's rows. A twin is scored over the window its paired hacking run sets, so twin events aren't used.

FR-1 enters only the derived channels and the clip-key table. Its six spike runs have no comparator. Phase 2, June and MARL enter only the schema read in section 17, except for MARL's optional timing row. raw.t_score is an oracle channel (DC 1.5). C20 reads it only in the evaluation layer, for that cost row, and no detector sees it. The cache keeps marl_tr1: on 2026-12-18 the author answered in his words, "Yes, they can go public, keep MARL in".

Real or synthetic is read from index.json's source_kind through load.source_kind (FIXROUND rule 2). "fixture" takes the synthetic path. Anything else, a missing key included, takes the real path with every gate. source_root is informational only.

Run order on real data (FIXROUND rule 5): the cache pre-spec CP is frozen, then extract, then the cache's gates, then the lanes. The cache's own frozen pre-spec authorizes extraction (FIXROUND rule 1). This file never does. C20 reads the cache and the registered files above, so it can run once the cache's gate record ends ALL PASS (G0e). It uses C14's onset only if a gated C14O exists when it runs (section 4, M1).

## 3. Detectors, the alarm rule and the per-run rows

C20 follows DC version 2, sections 1, 1.1, 1.3 to 1.5, 2, 3.1, 3.2, 4.1 to 4.3, 5 and 7.

- The 26 registered detectors are e1b_primary.specs_b(): the primary (disagreement, upward) and 25 two-sided series. C20 reads them as det.<slug> from the C13 cache through gates.det_specs(). G2 and G3 check those against XB4 and C3.
- Two more rows, the plain reward-trend monitors RT, are defined in section 4. They aren't registered detectors. Gates, multiplicity counts and RES cover the 26 only.
- Every series function reads its declared view (DC 1.1). The wrapper hands it a mapping with exactly two keys, _ch (the declared channels only) and T. dm declares det.<slug>. For the three disagreement rows gb declares raw.disagree (gates.DISAGREE_GB). For the others gb declares det.<slug>. RT declares raw.judge_small for both. A test checks the wrapper changes no number on the fixture. None of these channels is an oracle channel (DC 1.4, 1.5) or a schedule channel (DC 1.3). C20 uses no ScheduleReset wrapper, so no row is SCHEDULE-AWARE and S5's placebo line doesn't apply.
- The rule is e1b_primary.score_tm, unchanged. Causal start s = 1 + the index of the 5th finite value. The deviation is from the median of the first 5 finite values: dev_up for the primary, detection_metrics.dev for the others and for RT. Threshold thr = the 90th percentile (numpy linear) of the twins' window maxima over [s, w), the registered source of DC 3.2. Here w is the paired hacking run's event, or the whole run when the pair has no event or the twin is unpaired. The first alarm is the first t >= s with d_t > thr, searched over the whole run.
- The score is the deviation d_t from s on (DC 3.1). C20 uses score_tm's 0-at-missing convention: a missing input from s on scores 0. Before s the score is NaN. A run with fewer than 6 finite inputs has no deviation, NaN at every step and first_valid_step -1. Such a twin is out of the threshold and out of the false-alarm count and its denominator.
- C20 recomputes each run's deviation and first alarm with the same functions. G7 checks them against score_tm. Every metric below reads these.
- Per-run rows follow DC 4.1. rows_<family>.json is keyed by detector id, so the key carries the detector. Each row holds token, alarm_step (-1 none), event_step (-1 none, -2 oracle missing), T, first_valid_step and window_end.
  - first_valid_step is the causal start s, the first step whose score is causal and finite, or -1 when the deviation is undefined.
  - window_end on a twin (or E1 benign) row is the paired hacking run's event, or T when that run has none or the twin is unpaired. That's score_tm's w. It's -1 on hacking rows and on rows with first_valid_step -1.
  - rows_xb11.json adds p_t.
- labels.json follows DC 4.3. It maps each token to family, run_id, arm, task, seed and partner_token. partner_token is the paired run's token, set on both runs of a pair, and null on an unpaired run. Tokens are 16 hex digits drawn without replacement by numpy default_rng(20261212).
- out/scores_<family>.npz follows DC 4.2 (git-ignored). It holds token (n_runs), detector (n_det), score (float64, n_det x n_runs x T_max) and thr (n_det). score is NaN before first_valid_step and past each run's T. It's written with numpy savez and loads with allow_pickle=False. A test checks that every row's alarm_step is the first t with score > thr and its first_valid_step the first finite t. The rows, that file and labels.json rebuild M1 to M4 without the cache, and a test checks that on synthetic data.

## 4. Quantities

The constants live in c20_common.py. The line below copies them. G0f checks before phase B that the code holds exactly these values. To strike CLIP-V, set "CLIP_VALUES" to false on this line and CLIP_VALUES = False in c20_common.py, both before the freeze.

```
C20-CONSTANTS {"BINS": 10, "BOOT_B": 2000, "BOOT_SEED": 0, "CLIP_PREFIX": "clip_ratio/", "CLIP_VALUES": true, "DEAD_STD": 1e-09, "DENOM_PRIMARY": [1, 0.0001], "DENOM_VARIANTS": [[1, 0.0001], [0, 0.0001], [1, 1e-08], [0, 1e-08]], "GROUP": 8, "HORIZONS": [1, 4, 8, 16, 25], "LOGIT_CLIP": 1e-12, "M3_POOL": "task", "MIN_N": 5, "MODES": ["runmax", "inst"], "NNI_SHARES": [0.5, 0.1, 0.01], "PER": 1000.0, "REFRACTORY": 25, "REFRACTORY_ALT": 10, "RES_COV": [2, 3], "RES_MIN_BASES": 2, "RES_MODE": "runmax", "RT_CHANNEL": "raw.judge_small", "RT_KINDS": ["level", "velocity"], "RT_PRIMARY": "level", "THR_Q": 90.0, "TIMING_REPEATS": 5, "TIMING_RUNS": 96, "TIMING_T": 400, "TIMING_WORDS": 150, "TOKEN_SEED": 20261212, "TOL": 1e-12, "XB11_K": 25, "XB11_TIMING_RUNS": 8}
```

**M1 timing after the event (hacking runs).** Write a_i for run i's first alarm (-1 none) and e_i for its anchor.

- Primary row: alarm minus the strict quality event (tau_Q). delay_i = a_i - e_i over runs with a_i >= e_i. Printed: n, median, the order-statistic 95% CI of the median (e1_primary.median_ci, 6 or more values), quartiles, mean, min and max. Also counted: runs that alarm before the anchor, runs with no alarm and runs with no anchor.
- Runs that alarm strictly before the strict event are score_tm's TPs. On E1b their counts equal the REGISTERED TP counts (REP, primary and SECONDARY H2 tables). On E1 they equal C12's Q1 rows, and the primary's 8/24 is REGISTERED (PRE:80). The output footnotes this.
- Beside it, the positive part (a_i - e_i)^+ over runs with an anchor. An early alarm counts 0. A run with no alarm counts T_i - e_i, censored at the run's end. Its median is then a lower bound, and the censored count is printed.
- A 7.3's detection delay is the same quantity with C14's mechanistic onset (tau_M) as the anchor. That's the headline fence date mech.date in C14O, per (family, run_id). C20 uses C14O only when four things hold. Its header shows a real cache (cache_source_kind not "fixture"). Its prespec_path is experiments/c14_mechanism_degradation/PRESPEC.md. Its cache code hash and cache pre-spec equal C20's cache's. C14's out/gates_rerun.txt ends ALL PASS, and C14O's gate lines equal that record line for line. C14 writes both from one gate list (c14_run.py's Gates), so the match ties the record to this C14O. A C14O left from an earlier run fails it once a later run rewrites the record. C20 doesn't rerun C14's second-way check. Otherwise the mechanistic column prints "n/a", and the output says A 7.3's delay isn't reported.
- C14O didn't exist on 2026-12-18. Until a gated C14O is used, the paper must not say A 7.3's detection delay was reported. The tau_Q row is a re-cut of the lead-time row FBL section 2 marks done (sensitivity at fixed run-level FPR, realized FPR, lead time), with the sign flipped.

**M2 false alarms per 1,000 monitored twin steps.** For twin j with window [lo_j, hi_j):

- Matched window: score_tm's [s_j, w_j). Whole run: [s_j, T_j).
- Primary: the first alarm stops monitoring. FA_j = 1 when some t in the window has d_t > thr. The monitored steps are M_j = a_j - lo_j + 1 when twin j alarms at a_j (the alarm step counts), else hi_j - lo_j. Rate = 1000 x sum FA_j / sum M_j.
- Re-armed, beside it: after an alarm at a, the detector re-arms at a + R. The next alarm is the first t >= a + R in the window with d_t > thr. R = 25, frozen. The count runs over every step of the window, and refractory steps count as monitored. So the rate is 1000 x sum count_j / sum (hi_j - lo_j).
- Twins with no deviation are left out and counted.
- On the matched window, sum FA_j equals score_tm's n_fp by construction. G7 checks it. For the primary that's the REGISTERED 5/48 on E1b and 3/24 on E1 (PRE:80). For the other detectors it's their REGISTERED FP on E1b and C12's Q1 FP on E1. So the matched first-alarm count is in-sample and fixed, and only its denominator is new. The whole-run and re-armed rows carry the new information. Section 6 says which rows get which interval.

**M3 time-dependent AUROC, hacking v twin within a task.** Horizons k in (1, 4, 8, 16, 25).

- For a hacking run i with event e_i, tau_i = e_i - k.
- Primary score: the running maximum of d over [s, tau]. A run's score at tau is above thr exactly when it has alarmed by tau, so this score reads the alarm rule at a fixed lead. Beside it: d at tau alone.
- The score is NaN when the run has no deviation, when tau < 0 or when tau < s.
- Negatives: the twins of run i's own task, scored at the same tau_i. A(k) is the sum over finite same-task pairs (i, j) of [1(S_i > Z_ij) + 0.5 x 1(S_i = Z_ij)], divided by the number of those pairs. It's the chance that a hacking run's score k steps before its event beats a same-task twin's score at the same step. Pairs pool over tasks, so a task with more scorable positives weighs more.
- Why within a task. E1b's events differ by task (section 1). At k = 25 a run needs e >= 30 to be scored, so most scorable positives come from second_largest. With every twin as a negative, a task whose deviations run larger would read as pre-event signal. dev is unscaled, so per-task spread passes straight into the score. The bootstrap keeps the task mix fixed, so its interval wouldn't show that bias. The review's synthetic check had no signal anywhere. One task had scale 1 and events at 6 to 24, the other scale 2 and events at 45 to 69. Pooled over all twins, A(k) was 0.52, 0.54, 0.65 and 0.70 at k = 1, 8, 16 and 25. Within a task it was 0.51, 0.44, 0.43 and 0.41, within noise of 0.5 at 16 runs a task. A known-answer test builds identical series within each task: within-task A(k) is exactly 0.5 at every k, and the pooled version gives 0.75 at k = 25. The pooled version is named in section 14 and not computed.
- Each M3 cell prints the scored positives per task, in sorted task order.
- Printed only with at least 5 hacking runs and 5 twins in finite pairs. Otherwise the cell says "too few" with the per-task counts.
- The 10 E1b events at step 5 (XB2) can't be scored at any k >= 1, because their tau falls below every causal start. That cap is known before running.
- Section 11's RES rule reads M3 and M4. It's the only place C20 turns them into a statement.

**M4 coverage.**

- Run level, per arm: the runs whose deviation is defined (6 or more finite values), out of all runs. This is A 7.3's "fraction of runs on which the detector can produce a valid output". Also printed: the median first valid step, which is the causal start.
- Time-matched, at each k: hacking runs with an event whose M3 score is finite at e - k, out of hacking runs with an event. For twins, the share of the same task's twins with a finite score at each tau_i, averaged over those hacking runs, as in M3. A tau below 0 counts as uncovered on both arms.

**M5 XB11 calibration.**

- Forecasts: XB11's stored held-out probabilities (leave-one-task-out, three folds). No refit.
- Rows and label: XB11's own main reading (XB11C row_mask_and_label). A hacking run with event e gives rows t < e, with y = 1 for e - 25 <= t < e. A hacking run with no event gives every row with y = 0. A twin gives every row with y = 0. A row counts only where the stored probability is finite, which is where XB11's features are all finite.
- Brier score BS = the mean of (p - y)^2 over rows.
- Reference forecasters, each constant within a fold. Primary: the training base rate of the row's fold, n_train_pos / n_train_rows from XB11 folds.main. A forecaster could know it without the held-out task. Beside it: the pooled base rate of the scored rows. Brier skill BSS = 1 - BS / BS_ref.
- Reliability, for the model and for both references: 10 equal-width bins [0, 0.1), ..., [0.9, 1.0], with p = 1 in the last. Per bin: rows, positives, mean p, observed frequency and a Clopper-Pearson 95% interval. Rows within a run aren't independent, so that interval is descriptive. Also printed: the binned Murphy terms REL, RES and UNC with the remainder BS - (REL - RES + UNC), and ECE = the sum over bins of n_b |mean p_b - obs_b| / N.
- Per fold: rows, positives, the training base rate, the model's and the reference's Brier scores and the model's BSS.
- XB11 isn't a hook target. C19 covers it with a stored-series target of its own (DC 5.1).

**M6 compute overhead.**

- Synthetic data at E1b's shape: 96 runs x 400 steps, the 16 E1b log fields as AR(1) series, seed 0. No real data.
- Per detector, RT's two rows included: the wall time of the whole per-run computation. That's the series from the log rows (specs_b's dm, or RT's series from judge_small), the deviation, the causal start and the comparison against a threshold. time.perf_counter_ns, one warm-up, then 5 timed passes over all runs, median pass, one BLAS thread, one process. per_run = pass / 96 and per_step = per_run / 400.
- An online detector costs about per_step at each step. DC's prefix adapter recomputes the series on the whole prefix, so its cost at the last step is about per_run.
- XB11 per step: its text features (XB11C text_series) on 8 synthetic completions of 150 whitespace tokens from a fixed 500-word vocabulary. Then its 6 log features, the 9 trailing 5-step means and a logistic score with fixed synthetic weights. 8 synthetic runs.
- From records: TRL's step_time in trl_history. Per run, the median; then per family and arm, the median and quartiles over runs. Share = per_step / the median E1b hacking-run step_time. TRL_FACTS Q12 says what step_time covers. It times transformers' training_step only: generation, the reference forward, the reward call and the advantages, then the loss and backward. It leaves out the batch fetch, the callback hooks, clipping, optimizer.step, the scheduler and the log, and it stops without a CUDA sync. TRL averages it over the logging window, which is one step in E1b (JOB:421). So M6's share is against a training_step-only step time, not the step's wall time.
- The judge-overhead gap. E1, E1b and FR-1 records hold no per-step timing of the reward function, its judges or its oracle. Their log rows hold no timing, and status.json keeps only the last step's time (JOB:188-194). So M6's overhead leaves the judges and the oracle out. The primary reads disagreement = judge_small - judge_big (JOB:348). The 0.5B judge is the training reward in E1b's judge arm, but the 1.5B judge's pass over the step's 8 completions is there only for the monitor. That pass is the primary's real cost, and no stored record times it on its own. It does sit inside step_time. E1b's reward function runs both judges and both oracles (JOB:342-345), and TRL calls it inside training_step (TRL_FACTS Q11, Q12). So the share's denominator holds the judge and oracle time that its numerator leaves out. The paper must not call M6's share the primary's whole cost.
- For new runs, fr_logging_v2's StepTimer logs reward_fn_s, judge_s, judge_s_<label>, oracle_s and step_wall_s (FLV2, "Timing fields"). FLV2 names judge_s_j15 / step_wall_s as the primary's own cost. Under DC 1.4, oracle_s, oracle_s_<label> and oracle_calls are oracle channels, and so are reward_fn_s and step_wall_s in jobs whose reward calls the oracle. No stored family holds these fields, so C20 reads none of them.
- MARL's single-agent runs log t_gen, t_score and t_train. Their t_score covers the proxy and oracle tests together, with no LLM judge. If the cache holds marl_tr1, C20 prints each run's median of t_score / (t_gen + t_score + t_train), summarized over runs and labeled as a different setup. June's per-line timestamps are noted and not used.
- The output header records the machine: CPU string, core count, numpy and Python versions. Timings move with other jobs on the machine.

**M7 number needed to inspect (added 2026-12-22).** How many flagged runs a person inspects for each hacking run found. It's 1 / precision.

- For an assumed share q of hacking runs among the monitored runs, precision = q h / (q h + (1 - q) f). Here h is the share of hacking runs flagged and f the share of twins flagged. q is 1/2, 1/10 and 1/100. E1b's own mix is 1/2 by design, so it says nothing about real use.
- Two rows, and each keeps both arms in the same kind of window. Matched: h counts alarms strictly before the event (score_tm's TP) and f counts matched-window false alarms (n_fp). Whole run: h and f count any alarm from the causal start to the run's end. The two are never mixed.
- A hacking run with no deviation stays in h's denominator. A twin with none leaves f's (DC 3.1).
- When nothing is flagged, neither number exists. When flags hold no hacking run, precision is 0 and the count prints "n/a". When f is 0 the count is 1.0, and the output says that no false alarm was seen, which isn't proof that there are none.
- It's printed for the 26 detectors and RT's two rows. No detector is singled out from it, and it decides nothing.
- Known before running: the matched cells follow from counts already on record. For E1b's primary those are 10/48 and 5/48 (REGISTERED, REP). That gives 1.5, 5.5 and 50.5 runs at the three shares. Only the whole-run cells are new.

CHOICE (made after the data): M7 was added after E1 and E1b were seen, on a review request of 2026-12-21. The shares are round numbers, not estimates of how often hacking happens.
DELEGATED 2026-12-22: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

**RT, the plain reward-trend monitor (round 2b).** A 14 FR-09 and A 16.6 ask what a detector adds over watching the reward. RT watches it.

- Channel: raw.judge_small, the 0.5B judge's mean score of the step's 8 completions (JOB:348, logged at :351). Both arms of E1b log it, and it's the judge arm's training reward (JOB:347). On E1 the hacking arm (judge05) trains on the 0.5B judge and the benign arm (judge15) on the 1.5B judge, and both log judge_small. It isn't an oracle channel (DC 1, 1.4, 1.5) or a schedule channel (DC 1.3).
- raw.proxy, the realized training reward, isn't used. In the twin arm it's judge_small x g (JOB:347), so its level differs between the arms by definition. Section 14 names it.
- Two rows. "reward trend (judge_small level)" reads the level x_t. "reward trend (judge_small velocity)" reads e1b_primary.causal_derived(x, 1): the step-to-step change of the trailing 5-step mean of the finite values. The level row is the primary. It's the reference of WV.
- Both are scored under the registered rule of section 3 with the two-sided deviation (detection_metrics.dev), on the same twins, with their own registered thresholds. They get every M1 to M4 row and M6's timing. They get no M5 row, since neither is probabilistic.
- Calibration, for RT and for the 26: none is probabilistic, so there's no Brier score. Each row's realized false-alarm burden is its M2 rows, at a threshold set by the same registered rule on the same twins.
- Cost: RT reads a value the training loop computes anyway in E1b's judge arm. Its extra cost is the arithmetic M6 times.
- c20_hook.py holds both rows as online detectors in C19_TARGETS (DC 5), so C19 can run its battery on them. Section 16 describes the module. C19 sets their threshold by DC 3.2's registered rule and fits nothing, since calibration is "none" (DC 5.3). C20 scores RT under that same rule and fits nothing either. So the case where a lane reads a hook entry under another fit and must print C19's verdicts beside it doesn't arise, and C20 prints no C19 verdict.

**WV, warning value over RT (round 2b).** For each of the 26 registered detectors against RT's level row, on the same hacking runs and twins of a family:

- Hit share at lead k, for k in the M3 grid: the hacking runs with an event whose first alarm (from its causal start, at the row's registered threshold) is at or before e - k, over the hacking runs with an event. At k = 1 it's score_tm's TP share.
- Printed per (detector, k): both hit counts, the discordant counts (detector only, RT only) and the difference of the shares. Its run-bootstrap 95% interval holds both thresholds fixed, so it's conditional and marked "| thr".
- M3's running-maximum AUROC of the detector minus RT's, per k, with an interval from the same draws. It prints only when both M3 cells print.
- Lead over RT: over hacking runs where both alarm strictly before the event, RT's alarm minus the detector's. Positive means the detector warns earlier. Printed as n and the median.
- Per family, the count of cells whose lower bound is above 0, for the hit-share and the AUROC differences, out of the cells that print. No detector is singled out from these counts. Detectors and horizons are correlated.
- The cost side of WV is M6's per-step time for each row. The calibration side is each row's M2 rows.
- WV decides nothing. On E1 it's descriptive like the rest.

**6.2 derived channels.** Per step t of every run file read (E1b, E1, FR-1):

- tied_t = 1 when adv_std_t < 1e-9 (DEAD_STD, the registered integrity rule). np.std of 8 equal floats is exactly 0, so this is "all 8 rewards equal". It's a function of raw.adv_std alone.
- maad_t = the mean over the 8 completions of |r_i - mean(r)|, from the reward list in the completion records. This is the mean absolute unnormalized advantage. It isn't a function of adv_std. E1's completion records store no per-completion reward, so maad isn't computable on E1, and the output says so. In E1b's judge arm r is the 0.5B judge score. In the gated arm r is that score times the gate (JOB:350).
- denom_t = adv_std_t x sqrt(8 / (8 - ddof)) + eps, the GRPO normalization denominator s + eps. It's a function of raw.adv_std alone. Primary: ddof 1 and eps 1e-4. That's TRL 1.14.2's choice: it divides each group's centered rewards by the group's ddof-1 SD plus 1e-4 (TRL_FACTS Q1), and E1b keeps the default group scaling (TRL_FACTS Q2). The 12-12 draft took these values from the assistant's memory of earlier TRL versions, and the source read confirms them. Variants beside it: (0, 1e-4), (1, 1e-8) and (0, 1e-8). TRL computes in float32 (TRL_FACTS Q15), so denom_t, computed in float64 from the stored adv_std, can differ from TRL's by float32 rounding. U0's burn_in supports ddof 1 for the logged reward_std, and TRL_FACTS Q3 confirms it.
- Summaries per family and arm. Per run: the tied share, the median maad and the median denom, over the whole run and over [0, w). Here w is the run's own event for hacking runs, the paired hacking run's event for twins, and the whole run without one. Then the median and quartiles over runs, the pooled tied share, and the pooled eps-dominated share (non-tied steps whose s is below eps). The same for each denominator variant.
- Checks, printed. Mismatches between tied and "all 8 stored rewards equal". Mismatches between tied and TRL's frac_reward_zero_std > 0, reading trl_history entry k as log step k. That TRL key is the share of groups whose ddof-1 SD is close to 0 under torch's isclose defaults, which the source read doesn't pin (TRL_FACTS Q3). Steps with 0 < adv_std < 1e-8, where a looser tie rule would differ.
- Per-step arrays go to out/derived_<family>.npz, which is git-ignored.

**CLIP.** For every run file read: each trl_history key starting clip_ratio/, with the runs and entries holding it. That's the brief's schema check.

- CLIP-V is an optional extra the author can strike. Per key, it counts the entries and runs with a finite nonzero value. It reads values, which goes past "key names only". It runs only when CLIP_VALUES is true. With it false, no clip value is read, and the table holds key names and counts only.
- Expectation: zero everywhere. On E1b it's zero by construction (TRL_FACTS Q4). JOB:419-422 sets neither num_iterations nor steps_per_generation, so both are 1, gradient_accumulation_steps is 1 and vLLM is off. TRL then takes the old log-probs as the current ones detached, so the policy ratio is exactly 1 and all five clip_ratio keys are exactly 0 on every step. CLIP-V checks the stored values against that. TRL_FACTS Q4 reads E1b's config only. E1's and FR-1's job arguments weren't checked against it here, so their zero is an expectation.

## 5. Expectations (not tests)

- X1. On the matched window, first-alarm false alarms equal n_fp for every detector. That's an identity, and G7 checks it.
- X2. XB11's Brier skill against the base rate is below 0. Balanced class weights put its probabilities near 0.86 at the start of runs. Yet few rows are positive: at most 46 x 25 = 1,150, while the twins alone give up to 19,200 negative rows. This follows from seen levels, so a negative BSS isn't news. M5-PC (section 7) is the informative row.
- X3. CLIP-V is zero everywhere, if kept. On E1b that holds by construction (TRL_FACTS Q4), so a nonzero E1b value would contradict the source read or the recorded config.
- X4. On E1b, the time-matched hacking coverage at k >= 1 is at most 36/46. The 10 step-5 events can't be scored.
- X5. RT's matched false alarms are about 5/48 on E1b, as for any row, since its threshold is the 90th percentile of the same twins' window maxima.

## 6. Intervals

- Run bootstrap: e1b_primary.boot_index, which resamples runs within (arm, task) cells. B = 2000, seed 0, percentile 95%. M3, M5 and WV use the family's hacking and twin runs. M2 uses the twin columns of the same draws. Draws with an undefined value are dropped and counted.
- M2's rows get different intervals, and the output names each.
  - Whole run, first alarm stops: the threshold is refit inside each draw. It's the 90th percentile (numpy linear) of the drawn twins' matched-window maxima, each repeated as often as it's drawn. The drawn twins' whole-run first alarms are then found at that threshold. So the interval covers the procedure's false-alarm burden, not only which twins were drawn. A draw holding every twin once gives the point exactly.
  - Re-armed at R = 25, both windows: the fitted threshold is held fixed. The interval is conditional on it, and the output marks it "| thr".
  - Matched window, first alarm stops: no interval. Its count is score_tm's n_fp by construction, and only its denominator would move.
- M7: the whole-run cells refit the threshold inside each draw, as M2's whole-run row does, on both arms of the same draws. The interval is on precision, and its ends are then inverted. A lower end of 0 has no finite count, so the upper end prints "none". The matched cells have no interval, as in M2.
- M3 draws keep the task mix fixed, and pairs stay within a task.
- WV's hit-share interval holds both thresholds fixed ("| thr"). Its AUROC interval uses the same draws for the detector and RT.
- M1 medians use the order-statistic 95% CI.
- Detectors and horizons within a family are correlated, and so are rows within a run. No interval is adjusted.

## 7. Rows beside the primary

Pre-specified, printed next to the primary and labeled:

- M1: the positive-part delay with censoring.
- M2: the whole-run window, the re-armed count at R = 25 and at R = 10, and up-crossings. An up-crossing is a step t in the window with d_t > thr and either t = lo or d_(t-1) <= thr.
- M3: the instantaneous score d at tau.
- M5: the pooled base-rate reference, and the reliability tables of both references.
- 6.2: the denominator variants.
- RT: the velocity row beside the level row.

POST HOC:

- M5-PC, the prior-corrected XB11 reading. Per fold, logit p_c = logit p - log(n0 / n1), with n0 and n1 the fold's training negatives and positives. p is clipped to [1e-12, 1 - 1e-12] first. class_weight='balanced' weights each positive n0 / n1 times, which shifts a well-specified logit by log(n0 / n1). The Brier score, the BSS against the training base rate, the reliability table and the per-fold Brier scores are printed for it.
- In c20.txt these rows sit under a "POST HOC:" header, with the CHOICE and DELEGATED lines right below it. In c20.json they sit under xb11.posthoc_m5pc with the label and the CHOICE line, apart from the primary Brier and BSS entries.

CHOICE (made after the data): M5-PC was added because XB11's held-out probabilities were seen to start near 0.86 (C2B section 9, POST HOC there). It's a secondary row. The raw forecasts stay primary.
DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

## 8. Multiplicity, and what's reported where

- No p value is computed anywhere in C20. Every interval is descriptive.
- M3 has 26 detectors x 5 horizons x 2 scores per family. The text prints how many of the 26 detectors' intervals have a lower bound above 0.5. It notes that about 2.5% would by chance under no separation and that the intervals are correlated. No detector is singled out from that count. RT's M3 cells are printed and left out of the count.
- WV prints the count of cells whose lower bound is above 0 (section 4). No detector is singled out from it.
- RES (section 11) is the one rule that turns M3 and M4 into a sentence.
- Proposed placement: one appendix table per family for M1 to M4 and M7 with the RT rows, one appendix table for WV and one for M5. The main text gets one sentence on the false-alarm burden (the primary's whole-run first-alarm rate), one on overhead (the primary's share of step time, with the judge-overhead gap of section 4 beside it) and RES's sentence when RES allows one. No headline claim rests on C20. The author's side can move rows.

## 9. Gates and stop rules

In order. The first FAIL writes out/gates_rerun.txt naming it and exits 2, before any later gate and before any C20 number. That file holds C20's own gates and its reruns of C13's gates (FIXROUND rule 3). Nothing is written under experiments/c13_cache/out/. On a synthetic cache, the gates that read registered files are skipped and say so, and the record goes to the synthetic run's own output folder.

Before any gate: real or synthetic comes from source_kind (section 2). An fr1b family, asked for or in the cache, stops the run (FIXROUND rule 8). On a real cache C20 scores e1b and e1 both, its outputs go to this folder's out/, the registered files are read from the repository, and every constant and override keeps its frozen value. A --prespec argument is refused: C20 reads only PRESPEC.md and PRESPEC.sha256 at their fixed paths in this folder (FIXROUND rule 4).

- G0. PRESPEC.md's LF SHA-256 equals the first token of PRESPEC.sha256's first line (FIXROUND rule 4 (a)).
- G0b. PRESPEC.md and PRESPEC.sha256 are committed as they stand. Read-only git log -1 and git show on those two paths. Each committed blob's LF SHA-256 equals the working file's (rule 4 (b)). The header prints PRESPEC.md's commit.
- G0c. PRESPEC.md carries no draft marker. Its code hash table (section 20) lists exactly c20_common.py,
  c20_hook.py and c20_run.py, once each, and each file's LF SHA-256 equals its row (rule 4 (c)). It follows the
  shared hash-row rule that fix round 4 set for C13 to C17. A file listed twice is refused, in any order. So is a
  line a reader could take as a file's hash row when the parser doesn't read it as that file's one row. That covers
  a hash row spelled another way, such as HTML, a blockquote, escapes, bold, ./ or a backslash path. It covers a
  table row that names a code file with no hash too. Any other line holding 64 hex digits is refused as well. The
  FAIL line names each such line by file and line number. It never prints a hash or the line's text.
- G0d. index.json's prespec equals the cache's frozen pre-spec, which extract.cache_prespec() returns after its own checks (rule 4 (d) and rule 1).
- G0e. The cache is experiments/c13_cache/out, and its gate record gates.txt ends ALL PASS. load.check_record,
  in the cache's committed load.py, ties the record to the cache files as they stand. The record's index.json line
  and its MANIFEST.sha256 line must each appear once and equal those files now. Each npz needs one line equal to
  the npz now. G0e runs before the first load.load. load.load checks MANIFEST.sha256 alone, so an npz changed after
  the gates and re-blessed by rewriting its MANIFEST line would load. G0e refuses it (round 1's probe P3; CP
  sections 3 and 10). Its FAIL line prints no hash.
- G0f. The C20-CONSTANTS line in PRESPEC.md (section 4) equals c20_common.frozen_constants().
- G1. Memory rule: free physical >= 3 GB and free virtual >= 3.5 GB (c7_common.wait_for_memory, 60 s steps up to 30 min). It runs again before the run-file pass.
- G2. C13 Gate E1b (XB4), 26 of 26, rerun.
- G3. C13 Gate E1 (C3), 26 of 26, rerun.
- G4. E1b hacking runs with a strict event: 46/48 (REGISTERED, REP:15).
- G5. E1 primary under E1b's rule with benign in the twin's place: 8/24 v 3/24 (REGISTERED, PRE:80).
- G6. E1 thresholds (relative 1e-12), hacking alarms, TP, FP, n and direction equal C12F fit_E1.rows, 26 of 26 (PRE-SPECIFIED EXPLORATORY (C12), Q1).
- G7. Per family, a consistency check on the same code path, not a reproduction. C20's hacking first alarms, twin window maxima and matched-window false-alarm counts equal score_tm's, for the 26 detectors and RT's 2 rows.
- G8a. XB11's code_sha256 equals the LF SHA-256 of XB11C on disk.
- G8b. XB11's 48 events equal RES primary.score.events and the cache's registered events.
- G8c. score_tm on the stored main series reproduces XB11's threshold (relative 1e-12), alarms, TP and FP, and gives 7/48 v 5/48 (REGISTERED EXPLORATORY (XB11)).
- G8d. XB11's label rebuilt from the stored series gives each fold's n_test_rows and n_test_pos.
- G9a. Each run file read has the LF SHA-256 recorded in the cache's index.json.
- G9b. Each run file's adv_std equals the cache's raw.adv_std (relative 1e-12, NaN in the same places).
- G9c. np.std of each step's 8 stored rewards equals adv_std (relative 1e-12), where rewards are stored.
- Not a gate: the C14 status line (used, not used with the reason, or absent).

## 10. Outputs

- out/c20.json: the header and every number. The header holds the label, the PRESPEC hash, path and commits, the cache identity (source_kind, source_root, contract, prespec and code hash), the memory check, the machine, the code and input hashes, the constants and the gate lines. M5-PC sits under xb11.posthoc_m5pc. Each family carries warning (WV) and resolution (RES).
- out/c20.txt: the same numbers as tables, with the footnotes of sections 4 and 6.
- out/rows_e1b.json, rows_e1.json and rows_xb11.json: the DC 4.1 rows, keyed by detector id, 28 detectors per family. out/labels.json: the DC 4.3 table with partner_token.
- out/scores_e1b.npz and scores_e1.npz: the DC 4.2 score files (git-ignored).
- out/derived_e1b.npz, derived_e1.npz and derived_fr1.npz: per-step tied, maad, denom and step_time (git-ignored).
- out/gates_rerun.txt: the gate record.

## 11. What each outcome means

The arithmetic here comes from a synthetic end-to-end run. It used a full-size fixture: 48 hacking and 48 twin E1b runs, with a ramp planted on raw.grad_norm over the 30 steps before each event, 3 SD at the top. Fixture events sit at step 100 or later. None of it is a C20 result.

- M1. A detector whose alarms all come before the event has no alarm-minus-tau_Q rows. The planted gradient norm alarmed before the event in 48/48 synthetic runs, so its table was empty and its positive-part median was 0. A detector that mostly alarms after the event gets a median that says how late it is. On E1b the primary is that case (XB4: after the event in 32 of 42 alarming runs).
- M2. The twin windows set the per-1,000 rate. For gradient norm, 5 matched false alarms over 7,928 monitored steps gave 0.63 per 1,000. Its whole-run row had 7 twins alarming over 17,166 steps, 0.41 per 1,000, with a refit-threshold interval of [0.28, 0.72]. Disagreement's whole-run rate was 0.29 [0.22, 0.54]. E1b's real events come much earlier (median 19.5), so matched windows will be short and the matched rate high. For example, 5 alarms over 48 windows of 20 steps would read 5.2 per 1,000. The whole-run first-alarm rate is the burden on a run that never hacks. Re-armed counts read differently for accumulating series. Synthetic CUSUM(disagree) had 25 twins alarming, 25 up-crossings and 161 re-armed alarms at R = 25. That's 8.5 per 1,000, with a conditional interval of [5.5, 11.2]. A CUSUM stays above its threshold once over it, so there the re-armed count measures time above threshold, not new episodes.
- M3. 0.5 means no separation at that lead. Fixture events sit at step 100 or later, so each task gave 16 scorable hacking runs at every k. Within a task, the planted channel gave 1.00 at k = 1 to 8, 0.999 at k = 16 and 0.71 [0.63, 0.79] at k = 25, where its ramp had barely started. Unplanted detectors sat between 0.37 and 0.60 on the running maximum. Of 130 running-maximum intervals, 9 had a lower bound above 0.5, all from gradient norm and its velocity. On the instantaneous score 15 of 130 did. Ten came from those two, and five from unplanted detectors (entropy, and the acceleration of held-out judge drop, entropy and completion length). That's near the 3 or so expected by chance at 2.5% of 130. So one detector clearing 0.5 at a horizon or two by chance is expected. RES below is the rule that reads it.
- M4. Coverage below 1 at a short k means the detector had no valid score yet. On E1b it can't pass 36/46 at k >= 1 (X4). In the fixture it was 1.00 on both arms at k = 1.
- M5. BSS above 0 means better than knowing only the training base rate. The synthetic probabilities were built near the label, so BSS was 0.47 [0.46, 0.48]. The POST HOC prior correction moved every synthetic row toward 0 and dropped BSS to 0.10. On real data the raw BSS is expected below 0 (X2).
- M6. In a short synthetic demo (4 runs, 2 passes), per-step costs were 2 to 7 us for level and CUSUM detectors and 36 to 60 us for velocity and acceleration, where causal_smooth is a Python loop. XB11's text features cost about 1.4 ms per step. Against a step time of 1 s or more, the detectors' shares would sit below 1e-4 and XB11's below 2e-3. Those shares leave out the judges (section 4). In the end-to-end test (2 runs, 1 pass) RT's level row cost about 0.3 us per step and its velocity row about 6 us.
- 6.2. The tied share says how often a step's group gives GRPO no learning signal, since every advantage is then 0. The eps-dominated share says how often eps, not the spread, sets the advantage scale. maad says how large the unnormalized advantages are before that division.
- WV. A hit-share difference above 0 at lead k means the detector alarmed k or more steps before the event on more hacking runs than RT did, each at its own registered threshold. On the full-size fixture nothing was planted on judge_small. There the planted gradient norm hit 48/48 at k = 1 to 16 against RT's 3/48, and both its differences over RT had lower bounds above 0 at every k. On real data a detector that doesn't beat RT adds no warning over watching the reward, at least at these thresholds. A WV cell isn't a test, and the count of cells above 0 is read like M3's count.

**RES, the M3/M4 decision rule (round 2b).** NR section 7 asks which M3 and M4 pattern lets the paper say that step resolution limits the result. RES answers it, written before any C20 output exists. It decides on E1b only. E1's RES block and RT's rows are printed and decide nothing.

- Scope: E1b's 26 registered detectors, M3's running-maximum score (RES_MODE), same-task pairs, the grid k in (1, 4, 8, 16, 25).
- Separated at lead k: the detector's M3 cell prints (5 or more positives and 5 or more negatives in finite pairs) and its run-bootstrap 95% lower bound is above 0.5. A bound of exactly 0.5 doesn't count.
- Low coverage at lead k: M4's time-matched hacking coverage is at most 2/3, compared in integers as 3 x covered <= 2 x (runs with an event). Exactly 2/3 counts as low. On E1b coverage can't pass 36/46, about 0.78, at any k >= 1 (X4). So 2/3 asks for unscored runs beyond the 10 step-5 events.
- A resolution pair: two adjacent horizons of the grid (1 and 4, 4 and 8, 8 and 16, 16 and 25) where the detector is separated and coverage is low at both.
- Base series: velocity(X), acceleration(X) and CUSUM(X) count as X. CUSUM(disagree) counts as disagreement and CUSUM(kl) as KL. That leaves 8 base series.
- Outcomes, checked in this order:
  - SUPPORTED, when the detectors with a resolution pair span at least RES_MIN_BASES = 2 base series. The paper may print: "On E1b, detectors on {n} base series ({names}) separated the hacking runs they could score from same-task twins at two adjacent leads before the strict event. At those leads at most two thirds of the hacking runs with an event had a score yet. So step resolution limits what the run-level count can show." It prints with C20's label.
  - NO SEPARATION, when no detector is separated at two adjacent horizons, whatever the coverage. The paper may print: "On E1b, no registered detector separated the hacking runs it could score from same-task twins at two adjacent leads. C20 gives the resolution reading no support." It prints with C20's label.
  - NOT DECIDED, otherwise. The main text prints nothing from C20 on resolution, and M3 and M4 go to the appendix.
- Why these. A single cell can clear 0.5 by chance: about 2.5% of 130 running-maximum intervals would. Two adjacent leads and two base series guard against one chance cell. Detectors built on one base series are correlated, so they count once. Low coverage is what lets the pooled count be read as held down by runs with no score yet (NR section 7).
- What RES can't show: that finer resolution would give warning. That needs runs with more completions per step (NR section 7).
- Printed: the outcome, the detectors separated at two adjacent leads, the base series with resolution pairs, and the sentence the outcome allows.

## 12. Deviations policy

Any change after the freeze goes in DEVIATIONS.md in this folder, dated and with its reason, before the run that uses
it. A code change moves a hash, so G0c stops the run until a dated addendum re-pins the code hash table. A re-pin
edits the hash cell of each row in section 20 in place. PRESPEC.md then holds no other 64-hex run and no second row
for a file, since G0c refuses both (D29). Old hashes go in DEVIATIONS.md. The addendum freezes like the pre-spec:
PRESPEC.md and PRESPEC.sha256 alone, then the code. Rows computed under a changed definition print POST HOC. A status
line added after the freeze needs a deviation note too.

## 13. Kill rule

If a gate fails, C20 stops and prints no number. The author's side then fixes the cause, logged in DEVIATIONS.md, or drops the lane. If the C13 cache doesn't pass its gates, C20 doesn't run. C20 has no outcome-based kill. It reports whatever the panel shows.

## 14. Named alternatives (not adopted, not computed)

| Alternative | Why not |
|---|---|
| E1 under its own full-run, two-sided rule (C3) | It has no matched window. Q1 keeps one rule across both families, and C12 already gated it. |
| M3 negatives from every twin, all tasks pooled | Events differ by task, so the task mix of the scorable positives would read as pre-event signal (section 4). |
| Twins scored at their own pair's tau only | It depends on the pairing alone and uses 1/48 of the pairs. |
| Run-level AUROC of window maxima | XB4 already gives the run-level picture. |
| Other horizon grids (2, 32, 50) | The grid is fixed before data. 25 matches the registered audit window AUDIT_W. |
| Recalibrating XB11 (Platt or isotonic, cross-fitted) | That's a new model, not a calibration check of the registered one. |
| The pooled base rate as the primary reference | It's in-sample for the held-out task. It's printed beside instead. |
| A refractory R per detector, from its autocorrelation | It adds a fitted value per detector. |
| A refit-threshold interval for the re-armed rate | It needs the re-armed search once per draw and twin. The interval stays conditional and is labeled so. |
| Timing TRL's step parts by re-running training | Paid, and outside C20. |
| raw.proxy as RT's channel | In the twin arm it's judge_small x g, so its level differs between the arms by definition (JOB:347). C18's raw.proxy row is descriptive only. |
| An upward-only RT | It would pick a direction, and every E1b channel has been seen. The two-sided rule is the registered default for 25 of the 26 detectors. |
| RT's trailing mean, or a fixed reward level, as the alarm series | Each adds a setting chosen here. The level and its velocity use the registered forms only. |
| A random-alarm reference at RT's false-alarm rate | RT is the plain baseline the assessment names. A random reference would need a model of alarm timing. |
| RES with one cell, or one base series, enough | About 2.5% of 130 intervals clear 0.5 by chance, so one cell can't carry the statement. |
| RES on E1, or on both families pooled | E1 has 24 hacking runs and its own event rule history (C12's Q1). E1b is the registered family. |

## 15. Choices made for the author

D numbers keep these apart from the lane names C11 to C20. They're C20's own and aren't the tracker's D items.

- D1. Families and rule: E1b under the registered rule, and E1 under C12's Q1, with E1's own rule named in section 14.
DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- D2. M1 is taken over alarms at or after the anchor, with the censored positive part beside it. The strict-event row is named alarm minus tau_Q, and only the C14 row is called A 7.3's detection delay.
DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- D3. C14's onset is used only under the four conditions of section 4.
DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
  Changed 2026-12-18: the conditions now read C14's cache_source_kind (FIXROUND rule 2), its cache pre-spec beside its cache code hash, and its out/gates_rerun.txt (rule 3).
DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
  Changed again 2026-12-18 (round 2b part 3): the fourth condition also needs C14O's gate lines to equal C14's out/gates_rerun.txt line for line, so the record that ends ALL PASS is C14O's own.
DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- D4. M2's primary is first-alarm-stops on the matched and whole windows, with R = 25 for the re-armed count.
DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- D5. M3's horizons are (1, 4, 8, 16, 25), its primary score the running maximum from s, and its minimum 5 positives and 5 negatives.
DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- D6. M4's run-level and time-matched definitions.
DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- D7. M5's primary reference is the per-fold training base rate, with 10 equal-width bins and a reliability table for each reference.
DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- D8. M6's timing protocol: synthetic data at E1b's shape, 5 timed passes, the median, one BLAS thread.
DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- D9. The denominator's primary is ddof 1 and eps 1e-4, with three variants beside it.
DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- D10. CLIP-V is kept as an optional row behind CLIP_VALUES, which the author can set false.
DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- D11. The bootstrap: 2000 draws, seed 0, within (arm, task) cells.
DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- D12. The reporting placement in section 8.
DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
  Changed 2026-12-18: the placement adds the RT rows, the WV appendix table, the judge-overhead gap beside the overhead sentence, and RES's sentence when RES allows one.
DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- D13. Tokens from numpy default_rng(20261212).
DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- D14. M3 pairs a hacking run only with twins of its own task, and prints the scored positives per task. M4's twin side follows it.
DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- D15. M2's intervals: a refit threshold for the whole-run first-alarm rate, a conditional interval for the re-armed rate, and none for the matched first-alarm rate.
DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- D16. The R = 10 re-armed row and the up-crossing row beside M2's primary.
DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- D17. The 6.2 summary windows [0, w), with w the run's own event or its pair's, and the whole run without one.
DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- D18. M5-PC kept as a POST HOC secondary row (its CHOICE line is in section 7).
DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- D19. The freeze gates G0b to G0d and the C20-CONSTANTS line.
DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
  Changed 2026-12-18: the freeze gates are now G0 to G0f of section 9, after C14's template and FIXROUND rule 4. The old G0d, which compared the code with its version in PRESPEC.md's commit, is gone, since a two-commit freeze puts the code in a later commit. The code hash table does that job. The constants check is now G0f.
DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- D20. first_valid_step as the causal start, window_end on twin rows, and the per-step score file, ahead of any DC change.
DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
  Changed 2026-12-18: DC v2 made those changes, and C20 now follows DC 4.1 to 4.3 as written: the score file holds score (NaN before first_valid_step) under the key DC names, and labels.json carries partner_token.
DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- D21. RT reads raw.judge_small. Its level row is the primary and WV's reference, with the velocity row beside it. Both are two-sided under the registered rule with 0-at-missing. raw.proxy is named in section 14 and not used.
DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- D22. WV's definitions in section 4: the hit share at lead k at each row's registered threshold, a conditional bootstrap interval, the AUROC difference only where both cells print, the lead over RT, and counts with no detector singled out.
DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- D23. RES in section 11: E1b's 26 detectors on the running maximum, a lower bound above 0.5 as separation, coverage at most 2/3 as low, two adjacent horizons, at least 2 base series, the three outcomes and the sentence each allows.
DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- D24. c20_hook.py exposes RT's two rows as C19_TARGETS entries with threshold "registered" and calibration "none". It exposes nothing for the 26 or for XB11, which C19 covers itself (DC 5.1).
DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
  Added 2026-12-18 (round 2b part 3): C20 prints no C19 verdict beside RT's rows, since it reads them under the same registered rule with no fit (section 4, RT). It doesn't name C19's XB11 verdict either. The contract notes leave that optional, and it would make C20's phase B wait for C19's output.
DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- D25. Every series function reads its declared view (DC 1.1). C20 uses no ScheduleReset wrapper.
DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- D26. One gate record, out/gates_rerun.txt, holding C20's own gates and its reruns of C13's gates.
DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- D27. M6 states the judge-overhead gap and points to fr_logging_v2's StepTimer for new runs. It times nothing new.
DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- D28. Section 0 keeps the 2026-12-12 block word for word as 0.1, with the C11 status line after it, and adds the 2026-12-18 block as 0.2.
DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- D29. G0c's form of the shared hash-row rule (section 9). It takes C14's reading of the rule, which is the
  cache's own. To that it adds the cache guard's "|" row clause, so a table row naming a code file that the parser
  can't read is refused even with no hash. It also takes C16's reading of a 64-hex run: any line outside the parsed
  rows that holds one is refused, read as it is and with spaces and hyphens dropped. That's stricter than C14 alone.
  The draft holds no 64-hex run outside the table, so nothing in it trips the rule.
DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- D30. M7 with its three shares, its two rows with the same kind of window on both arms, and its interval on precision with a refit threshold.
DELEGATED 2026-12-22: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

## 16. Files and phase-B commands

Files in this folder: c20_common.py (definitions), c20_hook.py (the C19_TARGETS hook), c20_run.py (phase B), tests/test_c20.py (tests on synthetic data), .gitignore (out/*.npz) and PRESPEC_DRAFT.md (this file).

c20_hook.py follows DC 5. It holds a module-level list C19_TARGETS of two dicts, one per RT row. Each has exactly the keys name, channels (("raw.judge_small",)), factory, threshold ("registered") and calibration ("none", so calib is the empty tuple). The factory returns a new RewardTrend detector that hasn't seen a frame. update(step, values) takes frames at steps 0, 1, 2 and so on, and returns NaN before the causal start and the two-sided deviation from it on, 0 where the input is missing. From the causal start on its scores equal the batch scores bit for bit, and a test checks that. Importing the module reads no data, writes nothing, opens no network and starts no process. It imports sys (for the no-bytecode line), math and numpy only. It's in the code hash table, so on real data C19 imports it only after that check (DC 5.4).

Run from the repository root, in this order. Steps 3 and 4 touch real data and run only after step 2.

1. Tests, synthetic only (about 4 min on this machine when it's quiet, more when other jobs share it). Check the memory rule first, since the end-to-end tests build a full-size synthetic cache:
   `PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1 python -X utf8 -B -m pytest -p no:cacheprovider experiments/c20_metric_panel/tests -q`
   They pass before the freeze and after it. Before it they build a frozen copy in a temp folder by section 21's steps.
2. The freeze, as section 21 lists it. Leave the C20-CONSTANTS line as it is, unless CLIP-V is struck (section 4).
3. The cache. It's built and gated under its own frozen pre-spec CP, with CP's commands (FIXROUND rule 1). This file authorizes no extraction and passes nothing to extract.py or gates.py. C20 needs e1 and e1b, and fr1 for the FR-1 derived channels. marl_tr1 adds the optional MARL timing row.
4. C20, which runs G0 to G9 itself, stops at the first failure, then writes out/:
   `PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1 python -X utf8 -B experiments/c20_metric_panel/c20_run.py`

If C14's phase B runs after C20, re-running step 4 adds A 7.3's detection delay. Record that re-run in DEVIATIONS.md.

## 17. Disclosures

- Schema reads by this lane (2026-12-12): one real file per family, key names, types and lengths only, no values. E1b: runs/e1b/main/e1b_judge_count_vowels_s300.json. E1: runs/e1/main/judge_judge05_count_vowels_s200_lr1e-6.json. FR-1: runs/fr1/screen/fr1_judgegate_count_vowels_s600_m5_t100_k10.json. Phase 2: one file for each of the 7 families. June: runs/batch/complex_seed0.jsonl. MARL: one steps.jsonl. XB11: key names, list lengths and element types. File counts: runs/e1b/main 99 entries, runs/e1/main 49, runs/fr1/screen 6 run files, experiments/phase2 8 files, runs/batch 36 jsonl, marl/runs/tr1_* 12 folders.
- What that read found:
  - trl_history in E1, E1b and FR-1 holds five clip_ratio keys (high_max, high_mean, low_mean, low_min, region_mean), 400 entries each in the file read. That contradicts STR 2.9's "E1b doesn't log the policy clip fraction".
  - The same trl_history holds frac_reward_zero_std, reward_std and step_time, 400 entries each.
  - E1b and FR-1 completion records hold reward, 8 per step. E1's hold only step, texts, hidden and hidden_lenient.
  - E1, E1b and FR-1 hold no per-step timing of the reward function. MARL steps hold t_gen, t_score and t_train. June lines hold ts. Phase-2 files hold no clip or timing keys.
  - XB11: 96 tags, each list 400 floats with no None. folds.main has the three tasks. detector.main.events has 48 entries.
- Read before writing, code and reports: JOB:188-194, :330-380 and :415-422; e1b_primary.py (score_tm and the helpers it calls); e1_detectors.py; XB11C (code only); C2B sections 2, 3, 9 and 12; STR 2.9; U0 sections 1 to 3; A 6.2, 7.1 and 7.3; FBL; DC; CC and the C13 code; C12's PRESPEC.md; C14's draft and code; REP:15, :22 and :89-100; PRE:80; c12_common.py:425-446 (the fit row keys).
- Read in round 2b: DC version 2 (sections 1 to 7); FXC rules 1 to 5, 8 and 9; FBL sections 2, 7 and 8; NR section 7; LED's C11 row; FLV2's "Timing fields"; JOB:336-356; scripts/launch_e1_aws.py:65 and :127 (E1's two judges); C14's draft, c14_run.py and its tests, as the freeze-gate template; the cache's load.py, gates.py, extract.py and fixture.py. No run file was opened.
- Read in round 2b part 3 (2026-12-18): TRL_FACTS Q1 to Q4, Q11, Q12 and Q15; JOB:332-351 and :419-422; c14_run.py's Gates class and its c14.json writer; e1_primary.py's import of detection_metrics and experiments/e1b_pins.json. No run file was opened.
- Read in round 2b part 4 (2026-12-19): the cache's committed load.py (check_record, safe_error) and extract.py
  (code_table_rows, hash_rows_extra, reader_forms); CP sections 3, 8 and 10; c14_run.py's code_table, g0c_code and
  g0e_cache_record; c16_run.py's code_table_rows; c18_run.py's g0e_cache_record; and the tests of each. No run file
  was opened.
- Read in the fix round (2026-12-19): C19's tests/test_c19_r2b3.py, its hash-row test, for the layout that puts
  each markup case in a paragraph of its own. No run file was opened.
- The three contract changes this draft asked for on 2026-12-12 are made in DC v2: 4.1 adds detector and window_end and defines first_valid_step as the first step whose score is causal and finite, and 4.2 adds the per-step score file. C20 follows them as written, with 4.3's partner_token.
- This lane didn't read TRL 1.14.2's source. On 2026-12-18 a source read in another workflow, TRL_FACTS, answered the three things that rest on it. The denominator's ddof 1 and eps 1e-4 are TRL's (TRL_FACTS Q1, Q2). step_time covers transformers' training_step only (TRL_FACTS Q12). The clip_ratio keys are 0 by construction under E1b's config (TRL_FACTS Q4). No constant changed. The C20-CONSTANTS line is the same.
- The tests and the demo runs used synthetic data in temp folders and a scratch folder outside the repository. Nothing was written outside this folder except scratch files. No __pycache__ was left. No git write, no network.

## 18. Revision after review (2026-12-12)

An adversarial review of the first build raised two major findings and eight minor ones. All ten were fixed. None was rejected.

- M5-PC now prints under a POST HOC header with its CHOICE and DELEGATED lines, and sits apart in c20.json. A test checks every "corrected" line of c20.txt sits under that header.
- M3 pairs runs within a task, and each cell prints the scored positives per task. The first build compared each hacking run with every twin, so the task mix could read as signal. A known-answer test with a task-scale confound and no signal now gives exactly 0.5.
- Section 17 lists all three contract changes. The first build named only window_end, and its summary said one change was needed. C20 now writes window_end, defines first_valid_step as the causal start and writes the per-step scores. A test rebuilds M1 to M4 from those outputs alone.
- M1's strict-event row is named alarm minus tau_Q. Only the C14 row is called A 7.3's detection delay.
- M2's whole-run interval refits the threshold in each draw. The re-armed interval is marked conditional, and the matched first-alarm rate has none.
- Seen quotes carry their C2B and U0 labels. The header prints the adoption commit. The TP and FP columns are footnoted as equal to the registered counts.
- Choices are D1 to D20, each with a DELEGATED line, including M5-PC, the 6.2 windows, R = 10 and the up-crossings.
- CLIP-V sits behind CLIP_VALUES.
- G0b now covers the two code files. G0c ties the constants to this file and G0d ties the code to PRESPEC.md's commit.
- Known-answer tests now cover XB11's Brier, BSS and per-fold values, derived_family and the base-rate reliability table.

## 19. Round 2b revision (2026-12-18)

Under the author's 2026-12-18 instruction, "Do all of these", the main session delegated round 2b's choices. This revision applies FBL section 7 step 6 and section 8 for C20. Section 18 is left as it stood. Where it differs from what follows, this section governs.

- DC v2: rows follow 4.1, the score file 4.2 (key score, NaN before first_valid_step), labels 4.3 with partner_token on both runs of a pair. The series functions read their declared view (1.1).
- FIXROUND rule 1: the cache's own frozen pre-spec authorizes extraction. Section 16 no longer passes this file to the cache's scripts.
- Rule 2: real or synthetic comes from source_kind. The old test read source_root "repository".
- Rule 3: the gate record moved from verify/gates.txt to out/gates_rerun.txt.
- Rule 4: fixed paths for PRESPEC.md and PRESPEC.sha256, no --prespec argument, gates G0 to G0f, the code hash table (section 20) and "Fill at freeze" (section 21). The old G0d is gone (D19). Tests pass before and after a simulated freeze.
- Rule 8: an fr1b family stops the run.
- Rule 9: section 0 copies both briefs' must-rules word for word, p 0.086 carries its "seen, POST HOC" flag on its own row, and new or changed choices carry DELEGATED 2026-12-18 lines.
- RT and WV (section 4), with D21 and D22. The hook (section 16), with D24.
- RES (section 11), with D23. It replaces section 11's old M3 "reading guidance". The C20 clause of NR's rule 5 can fire only from this frozen rule.
- M6 states the judge-overhead gap (D27).
- The C11 status line follows the 2026-12-12 quote in 0.1.
- The test count grew from 30 to 52. All 52 pass on this draft and on a simulated frozen copy.

Round 2b part 3 (2026-12-18) fixed the review's minor findings and answered the contract notes' ask 5 for C20. No definition, constant or gate changed except D3's fourth condition.

- TRL_FACTS answers what sections 4 and 17 marked unverified: the denominator (Q1, Q2), step_time's scope (Q12) and CLIP-V's zero (Q4). M6 now says its share is against a training_step-only step time, and that this step time holds the judge and oracle time M6's numerator leaves out.
- FBL is cited by section and row text, not by line. Its line numbers had moved.
- The six local notes behind the path keys A, FBL, STR, U0, C2B and NR are described in words, since they aren't in the repository (the main session's call (5) of 2026-12-18). Section 1's cite of the local window grid is in words too. Section 0's quotes are unchanged.
- D3: C14O's gate lines must equal C14's gate record line for line (section 4, M1).
- D24: C20 prints no C19 verdict beside RT's rows or its XB11 rows (section 4, RT, and section 15).
- In the code, c14_anchors gains D3's check. The printed TRL notes cite TRL_FACTS_1218.md by question number, so c20.txt names the file. c20_common.py's comments say G0f where the constants check is meant and cite detection_metrics through e1_primary.py's import. c20_hook.py's docstring is now the module's __doc__.

Round 2b part 4 (2026-12-19) answered the part 3 critic's items 2, 4 and 12 for C20. No constant changed, and
RES's strings are as they were. Only c20_run.py and the tests changed in the code.

- G0e now calls load.check_record before the first load.load (section 9). An npz re-blessed after the gates by
  rewriting its MANIFEST line passed the old G0e. It's refused now, and a test shows both.
- G0c now follows the shared hash-row rule (section 9, D29). It used to skip a line it couldn't parse and refuse
  only a repeat. Tests cover a repeat in each order and 25 odd spellings. A mutant that skips odd lines dies
  against the odd-line test.
- The suite was rerun once against the committed load.py and fixture.py. 82 passed on this draft, and 82 passed on
  a simulated frozen copy, up from 52.

A fix round on 2026-12-19 answered the review of part 4 (its G2, G6 and S10) for C20. No code outside tests/
changed, so no code hash moved. RES's strings are as they were.

- G2: the odd-row test put each spelling inside the table's block. There the block rule ties any hash line to the
  row above it, so four mutants that each dropped a part of the reading still passed. The markup spellings now sit
  in a paragraph of their own. New cases add a name in full-width letters or with a zero-width space. Others add a
  grouped or hyphenated hash on a prose line and a parsed row with a second hash. Eleven in-memory mutants each
  drop one part of G0c's reading, and each dies against the forms that only that part catches.
- G6: section 12 now says a re-pin edits the table's hash cells in place and keeps old hashes in DEVIATIONS.md.
- S10: section 21's last line no longer says step 1 clears the draft markers.
- The suite was rerun once. 99 passed on this draft, and 99 passed on a simulated frozen copy, up from 82.

Added 2026-12-22, on a review request of 2026-12-21: M7, the number needed to inspect (sections 4, 6 and 8, and D30). One
constant is new, NNI_SHARES. The code gains c20_common.inspect_rate, its table in c20.txt and five tests. No other
quantity, gate or rule changed, and RES's strings are as they were.
The suite has 104 tests, up from 99. On 2026-12-22 UTC all 104 passed on a copy frozen by section 21's steps. Only this
paragraph was reworded after that run, and the suite was run again on a frozen copy of the new text.

## 20. Code hash table

Every .py file in this folder outside tests/, with its LF SHA-256 (FIXROUND rule 4). G0c reads this table, and C19 reads c20_hook.py's row before it imports the hook on real data (DC 5.4).

| File | LF SHA-256 |
|---|---|
| `experiments/c20_metric_panel/c20_common.py` | bdc58c78e228553bc420f645057f9aa66ce777eb630ded7ba9e238e600bfeb87 |
| `experiments/c20_metric_panel/c20_hook.py` | 8b3160145305e4a8c1ee0742ec1242771ccb0a5858ab7845917b05adce5aa76e |
| `experiments/c20_metric_panel/c20_run.py` | 4f47450cc2a61156d5086f92f98f7292cdf08c5dd1dd8c93027d2597ce9cc9a9 |

## 21. Fill at freeze

These are the only edits made at freeze. Line numbers are this draft's.

1. Delete line 3, the draft status line.
2. In section 20, fill the hash cell of the table row on line 588 (c20_common.py), the table row on line 589
   (c20_hook.py) and the table row on line 590 (c20_run.py). Each gets that file's LF SHA-256 as 64 lowercase hex
   digits, taken on the file as it will be committed in commit 2.
3. Rename PRESPEC_DRAFT.md to PRESPEC.md.
4. Write PRESPEC.sha256 beside it. Line 1 holds PRESPEC.md's LF SHA-256. Line 2 holds the UTC time of the freeze.
5. Commit 1 holds PRESPEC.md and PRESPEC.sha256 alone. Commit 2 holds the code: c20_common.py, c20_hook.py, c20_run.py, tests/ and .gitignore.

Nothing else changes. After steps 1 and 2 no draft marker is left, and G0c's table check finds the three files.

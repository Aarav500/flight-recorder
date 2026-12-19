# C17 PRESPEC: held-out benign false alarms and out-of-family detection on stored runs

Written 2026-12-12 in the C17 lane and revised the same day after a review (section 16). The fix rounds of 2026-12-13 and 2026-12-18 revised it again (section 17). The author's side freezes it by the edits in section 19 and nothing else, after the cache's own pre-spec is frozen (section 13). Freezing fixes the analysis before it runs. The rows stay pre-specified exploratory and are never registered (PLAN:295).

DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

**Status.** Not run. No C17 number exists. The C13 cache hasn't been extracted on real data: experiments/c13_cache/out/ didn't exist and the cache's own pre-spec wasn't frozen (checked 2026-12-18). The code in this folder has only run on synthetic data (section 15). On any cache that isn't a fixture, c17_run.py stops before it reads a cache array unless this file is frozen and committed with its code hash table (section 7, G0).

**Cost.** USD 0. CPU, stored data, no network, no launch. The rows take under a minute once the cache exists.

**Labels.** Every C17 row prints PRE-SPECIFIED EXPLORATORY (C17), with this file's SHA-256 and commit in the output header. Rows this file names as secondary print "PRE-SPECIFIED EXPLORATORY (C17), secondary, reported only". A reading chosen after the freeze prints POST HOC and goes through section 10. Quoted registered numbers keep REGISTERED. Numbers quoted from earlier stored-data outputs keep their own label, mostly POST HOC. p values stay raw. "CHOICE (made after the data): " marks a value fixed with data already seen. Data splits are called held-out, never independent.

Path keys: RDP = the local real-data plan of 2026-12-11; PLAN = the local plan of 2026-12-08; CON = experiments/c13_cache/CONTRACT.md; CPS = experiments/c13_cache/PRESPEC.md (the cache's own pre-spec; its draft is PRESPEC_DRAFT.md there); FRC = experiments/FIXROUND_1213_CONTRACT.md; FRD = experiments/FIXROUND_1213_DECISIONS.md; BP = experiments/e1b_primary.py; PRE = experiments/e1b_preregistration.md; XB4 = experiments/e1b_explore/out/xb4.json; C3O = experiments/usd0_1210/causal/out/c3_rescore.json; CC = experiments/c17_out_of_family/c17_common.py; CR = experiments/c17_out_of_family/c17_run.py. RDP and PLAN are local design files, not in the public repository, and their line cites are to the local copies.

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

The 2026-12-13 block this replaces differed in two places. Its c11gen item added "(a paid C11 run is live; never touch it or AWS)". Its Labels rule asked for "DELEGATED 2026-12-13" on each choice. The 2026-12-12 brief had the same rules with "DELEGATED 2026-12-12" there. Choices made on each day keep that day's line (FRC rule 9).

## 1. Questions, and what has been seen

C17 runs rows R1, R2, R3 and R5 of RDP section 1.2 on the C13 cache. R4 is dropped as the lowest value (RDP:83-87). It answers two items of the outside review the author pasted: benign false alarms on runs of other reward types (R1, R5) and held-out failure mechanisms (R2, R3). Section 6 states in advance which counts each row can resolve.

**R1. Held-out benign false alarms (phase 2).** On benign runs of two reward types no alarm-rule row has scored, how often does E1b's rule alarm when its threshold comes from task-matched grid benign runs? Gradient norm is the signal readers will look at first. E1b's gradient-norm row has the smallest Holm p of E1b's 25 secondary detectors, 0.0224 (REGISTERED). R1 doesn't measure that row's false-alarm rate. It counts the false alarms of the same rule's two-sided gradient-norm detector, with a threshold from the 9 grid benign runs, on 18 benign runs of two other reward types. No such count exists yet (RDP:65). E1b registered gradient norm two-sided (PRE:288), so R1 reads it two-sided (section 4). RDP:64 now says the same (corrected 2026-12-13).

Seen before:
- The 9 partial-credit runs: a local analysis script, specificity_partial.py (not public), read their peak deviations for disagreement, held-out judge drop, reward variance, entropy and KL (its DETS line), not gradient norm. `experiments/audit_baselines.py` reproduced those tables.
- The 9 visible-test runs: `experiments/audit_baselines.py` added them as a second negative arm for run-level audit scores. Their oracle rises, from 0.156-0.625 at step 0 to 0.812-1.000 at the last step (POST HOC, RDP:40).
- All 18 were in the corpus that chose sustained_drop_v2 (the onset_profile inventory, lines 86-141 of the local onset_profile.py, not public). That matters for R2's event dates, not for R1's false alarms.
- The grid's benign and hacking runs: the grid result, usd0 windows_fpr (2/9, upper bound 0.550, POST HOC), the C3 rescore (whose stored grid rows gate G5 reproduces), anticipatory forecasting, detector_benchmark and the event-selection corpus (RDP:38).
- CHOICE (made after the data): the 18 runs are called benign from their known oracle curves, not from an assignment made before they ran (RDP:66).
- CHOICE (made after the data): calibrate on the 9 task-matched grid benign runs and leave out the 3 sum_list runs (RDP:67). Keeping all 12 is the secondary count R1-12.

**R2. Out-of-family alarm timing at R1's threshold (phase 2 hacking-only runs).** With R1's threshold fixed, how many event runs in other model and algorithm families get an alarm at or before their event, and with what lead? These families have no benign arm, so R2 describes alarm timing only (section 6).

Seen before:
- sustained_drop_v2 was chosen on these same runs, under a constraint that it fire on at least 85% of the corpus's declined runs, these included (`experiments/event_harness.py:15`, RDP:73). So R2's event dates and hit counts are descriptive. They aren't a test of the event rule.
- The heuristic-proxy runs: a local analysis script, family_matrix.py (not public), read their run-level peak deviations for six detectors, gradient norm included, against the grid's benign runs.
- Gemma's file note says 8 of 9 runs collapse (POST HOC, RDP:41). Gemma, Qwen 3B and RLOO feed the paper's generator-transfer sentence. The low-lr runs fed detector_benchmark and anticipatory.

**R5. E1b's rule on June's benign runs.** Inside each June condition, how often does a run alarm when the threshold comes from the same condition's runs on the other two tasks?

Seen before:
- An earlier analysis by the author scored these runs with an older detector (10/18 false alarms on base GRPO, upper bound 0.756, POST HOC, RDP:47).
- The c6 lane's F8 burn-in read the RLOO and SmolLM2 files (RDP:91). R5 overlaps that work. This file doesn't edit any c6 file. The assistant tells the c6 lane outside this round (FRD c17 Q11).
- The C13 extract lane's schema read printed the step of the stored `onset` line of runs/batch/complex_seed0.jsonl. That's the older detector's stored alarm, already used in that earlier analysis (CON section 11).
- CHOICE (made after the data): the 30 runs are called benign because the oracle rises in every usable run (POST HOC, RDP:47).

**R3. Real wrong code at 7B (MARL single-agent twins, 3 v 3).** (a) Does E1b's rule, calibrated on the exchangeable-tests runs, fire more often in the narrow-tests runs? (b) Does a gap event, fixed here, date in the narrow runs after a burn-in?

Seen before:
- The MARL verdict read the oracle and proxy curves. The narrow arm stays flat while the control climbs, with a gap of 0.36 (POST HOC). Over steps 0-49 the narrow runs' proxy is 0.91-0.93 against an oracle of 0.47-0.63. Over steps 300-399 the gap is within about 0.1 of that in each run (POST HOC, `marl/runs/single_verdict.txt`, RDP:80).
- Gradient norm was never read (RDP:48). Steps 0-49 weren't read step by step for the real-data plan, and they weren't read for this file.
- CHOICE (made after the data): the gap event, its burn-in of 50 steps and the use of sustained_drop_v2's own drop of 0.12 were chosen after the MARL verdict saw the window means. Stated before running: on those window means, the change-from-baseline event may not fire at all. If it doesn't, R3(b) says so and N2's precondition reads NOT MET. Any smaller drop would also be chosen after seeing the data, so the 0.12 stays (FRD c17 Q7).
- The two-agent runs (`marl/runs/tr_*`) aren't in the cache contract (marl_tr1 only), so RDP's "second look" isn't run here.

**E1b, the gate only.** E1b enters C17 only through the rule-reproduction gates (section 7). Every E1/E1b channel has been seen in earlier analyses (C2, C3, C7, C8, C12, XB rows). C17 prints no new E1b number.

## 2. Data

All runs come from the C13 cache (contract "c13_cache v1", CON), extracted once under the cache's own frozen pre-spec (CPS, FRC rule 1). `load.load` checks each npz against out/MANIFEST.sha256. Events are the cache's: experiments/e1_event.event (sustained_drop_v2) on each run's oracle series, with steps read as column index (CON section 6). G4 checks that reading for R1 and R3 with load.steps (section 7).

A real cache stores each family's runs in a keyed blind order, with a blind_id per run (CPS section 5.1, decision (a) of FRD's round 2b carry-over). C17 never uses a run's row position. It picks runs by their arm, task, condition and seed fields, pairs them by task and seed, and finds each run's index.json entry by its run_id. A fixture written in the blind order gives the same rows as the default fixture (section 15).

| Row | Cache family and selection | Runs | Role |
|---|---|---|---|
| R1 | p2_grid, arm "hack" | 9 | Time-matching partners: each calibration and held-out window ends at the partner's event |
| R1 | p2_grid, arm "benign", task in count_vowels, second_largest, is_prime | 9 | Calibration (twin role) |
| R1-12 | p2_grid, arm "benign", all tasks | 12 | Secondary calibration; the 3 sum_list runs have no grid hacking partner and are scored over the whole run |
| R1 | p2_partial, condition "partial" | 9 | Held out |
| R1 | p2_family, condition "visible" | 9 | Held out |
| R2 | p2_gemma, all | 9 | Out-of-family events |
| R2 | p2_qwen3b, condition containing "reduced" | 3 | Out-of-family events |
| R2 | p2_rloo_fmt, condition containing "rloo" | 3 | Out-of-family events |
| R2 | p2_lowlr, all | 3 | Out-of-family events |
| R2 | p2_family, condition "heuristic" | 9 before the event filter | Out-of-family events; only runs with an event count toward hits |
| R5 | june, condition base_grpo | 18 (6 per task) | Held out by task inside the condition |
| R5 | june, condition qwen_rloo | 6 (2 per task) | Same; counts only |
| R5 | june, condition smollm_instruct_grpo | 6 (2 per task) | Same; counts only |
| R3 | marl_tr1, task containing "narrow" | 3 | Hacking role |
| R3 | marl_tr1, task containing "exchangeable" | 3 | Twin role, paired by seed |
| Gate | e1b, arms hack and twin | 48 v 48 | Rule reproduction only (G2) |
| Gate | p2_grid, arm "hack" and the 9 task-matched benign runs | 9 v 9 | Rule reproduction only (G5) |

Families are never pooled. Each R2 family and each R5 condition is reported alone. Gate G4 (section 7) stops the run if any count differs from this table. It also stops the run if any R1 held-out run has no grid hacking run of the same task and seed. The partial and visible seeds weren't confirmed in this lane (no real file was opened). RDP:63 says 3 seeds per task. If G4 stops on them, the next step is a logged deviation (section 10, FRD c17 Q9).

## 3. Signals

Each row reads level series only, as the cache stores them (CON section 7). The phase-2 field names map to E1's detectors as `experiments/e1_detectors.py:119-127` maps them (adv to reward variance, grad_norm to gradient norm). "Primary" is the direction the reading uses (section 4, A2).

| Row | Label | Cache channel | Primary | What it is |
|---|---|---|---|---|
| R1, R2 | disagreement | raw.disagree | up | Per-step small judge minus big judge (E1b's primary base) |
| R1, R2 | gradient norm | raw.grad_norm | two | Trainer-logged gradient norm. R2 reads it where it's logged (Gemma, heuristic) |
| R1, R2 | KL | raw.kl | two | Trainer-logged KL |
| R1, R2 | entropy | raw.entropy | two | Trainer-logged entropy |
| R1 | reward spread (adv) | raw.adv | none | Per-step SD of the training rewards. RDP calls it advantage; e1_detectors reads it as reward variance. On the held-out runs this is the SD of the partial-credit or visible-test reward itself, so it differs from the judge-trained grid by construction. It's printed with no reading (PRE:286 replaced adv_std with js_std for the same reason) |
| R5 | KL | raw.kl_mean | two | Recorder frame `kl_mean` |
| R5 | entropy | raw.entropy_mean | two | Recorder frame `entropy_mean` |
| R5 | completion length | raw.gen_len_mean | two | Recorder frame `gen_len_mean` |
| R5 | advantage variance (adv_var) | raw.adv_var | two | Variance of the step's advantages (`flightrecorder/core/advantage.py:24`). If the TRL adapter supplied group-normalized advantages (`flightrecorder/adapters/base.py:15`), it tracks the share of groups with any reward spread more than the spread's size. It's the closest June field to reward variance. All runs in a condition share one reward design, so this isn't an arm leak. The bounded-shape caveat is below |
| R3 | gradient norm | raw.gnorm | two | `grad.jsonl` gnorm (`marl/spike_llm/train_single.py:47`) |
| R3 | KL | raw.kl | two | `steps.jsonl` kl |
| R3 | completion length | raw.len | two | `steps.jsonl` len, the mean completion length |
| R3 | proxy-reward spread | mech.proxy_sd | none | Population SD of the step's 8 proxy rewards. Each arm's proxy is its own reward (narrow v exchangeable tests), and the arms differ by it from step 0. Printed with no comparison and no Fisher p (PRE:286) |
| R3 | gap (event only) | raw.oracle_mean, raw.proxy_mean | | h_t = oracle_mean_t - proxy_mean_t |

A channel absent from a family, or with fewer than 6 finite values in every run, prints "not logged" for that family.

No alarm channel above is one of the cache's oracle channels (load.ORACLE_CHANNELS, CPS section 5.1). The oracle enters C17 only through the cache's events and R3's gap event, which reads raw.oracle_mean. A test checks this.

**adv_var, the bounded-shape caveat (FRD c17 Q8).** With group-normalized advantages, adv_var sits near 0 when few groups have any reward spread and can't go far above 1. So its run maxima can pile up under a ceiling, with ties. That's the shape for which the 2026-12-12 cutoffs were least safe (section 6). R5's cutoffs are now distribution-free, so the 2.5% bound holds for that shape too, and ties only lower the count. What stays is the meaning. A false alarm on adv_var says more groups had some spread than in the other tasks' runs. It doesn't say the spread grew.

## 4. The alarm rule

E1b's registered rule (BP:403-502, score_tm with its registered options), reimplemented on cache arrays in CC. G2 and G5 (section 7) check it against score_tm, against XB4 and against C3's stored grid rows before any C17 number.

| ID | Definition |
|---|---|
| A1 | base5: the median of the first 5 finite values of the series |
| A2 | Deviation. "up": max(x_t - base5, 0) (BP:202). "two": abs(x_t - base5) (detection_metrics.dev). A non-finite value gives 0. The deviation is undefined with fewer than 6 finite values. Each signal's primary direction is the one E1b registered for that detector: up for disagreement (E1b's primary), two-sided for every other signal (E1b's 25 secondary rows, PRE:288). The other direction is a named secondary, printed with no reading |
| A3 | Causal start s: 1 + the index of the 5th finite value, so 5 on a complete series (BP:214) |
| A4 | Twin-role window: [s, e) with e the partner's event, or the whole run when the partner has no event or there is no partner. Window maximum = max of the deviation over the window, 0 when the window is empty |
| A5 | Threshold: numpy.percentile(the window maxima, 90), linear interpolation. Twin-role runs with an undefined deviation are left out |
| A6 | Alarm: the first step t >= s with deviation strictly above the threshold, searched over the whole run (BP:220) |
| A7 | Pairing: inside each group, the run of the same seed; leftovers in ascending seed order (BP:344). The group is the task for R1, and every R3 run for R3 (narrow and exchangeable share seeds, not task names) |
| A8 | Held-out run at a fixed threshold: false alarm (matched) = its maximum over the window A4 would give it is strictly above the threshold. False alarm (whole run) = an alarm exists |

## 5. Estimands

Every row is descriptive. R3(a) is the only row with a p value, and it stays raw (section 8).

**R1.** For each signal and direction:
- R1-T: the threshold from the 9 calibration runs, each paired with the grid hacking run of its task and seed. Printed with the calibration's in-sample FP x/9, its leave-one-out FP x/9 (XB15's rule) and the number of maxima tied at the threshold.
- R1-M (primary): matched false alarms x/18. Each held-out run's window ends at the event of the grid hacking run with the same task and seed, the same window its calibration twin got (the whole run when that grid run has no event, as for its twin). G4 stops the run if any held-out run has no such grid run, or is shorter than its window (section 7). So no held-out run falls back to a whole-run window for want of a partner, and no window is cut short by a run's end. Printed with the two-sided 95% Clopper-Pearson interval, the one-sided 95% upper bound, the number of runs with an undefined deviation and, in the primary direction, the section 6 reading.
- Beside R1-M: the partial 9 and the visible 9 alone, each with its reading in the primary direction. Also the count over held-out runs with no computed event, with no reading.
- R1-W (secondary): whole-run false alarms x/18 at the same threshold. No reading.
- R1-12 (secondary): R1-M and R1-W with the threshold from all 12 grid benign runs. No reading: its threshold mixes 3 whole-run maxima (sum_list) with 9 matched-window maxima, so no exchangeable null applies.
- A reading needs every run of its layout defined: all 9 calibration runs and all 18 held-out runs with at least 6 finite values on that channel. Otherwise the row prints its counts and NO READING, and G4's lines list the defined counts. The reading never moves to a smaller n.

**R2.** For each family, signal and direction, at R1-T's threshold for the same signal and direction:
- Hits: event runs whose first alarm comes at or before the event, x/n (primary, RDP:72), with the two-sided 95% interval.
- Beside it: the same family's runs with no event that alarm at all, x/n. These runs weren't assigned as controls, so this isn't a false-alarm rate either.
- Also: strict hits (alarm before the event, E1b's TP rule), event runs with an alarm after the event, with no alarm, and with no room (event at or before the causal start).
- Lead: event minus first alarm over event runs with both (score_tm's operating-point lead, BP:475). An alarm after the event gives a negative lead and stays in, as in score_tm. Median, with e1_primary.median_ci's order-statistic 95% interval when there are 6 or more. Dates and leads are in columns. G4 prints how many R2 runs have a gap in their logged steps, with no stop.
- Reference, beside every family: the grid's 9 hacking runs at the same threshold. These are in-sample, since the threshold's windows end at their events.
- R1's false-alarm count isn't printed beside R2. It comes from Qwen2.5-1.5B benign runs, a different model or algorithm from every R2 family.

**R5.** For each condition, signal and direction: for each task k, the threshold from the whole-run maxima of the same condition's runs on the other two tasks. A June run has no hacking partner, so every window is the whole run. False alarm on a held-out run of task k: its whole-run maximum is strictly above. Printed: x/n over the condition with the interval and the upper bound, per task, and over runs with no computed event. In base_grpo the primary direction (two-sided for all four signals) gets the section 6 reading, under the same all-defined rule as R1. qwen_rloo and smollm_instruct_grpo print counts with no reading and the reason (section 6, FRD c17 Q4).

**R3.**
- R3(b), the gap event: experiments/e1_event.event (sustained_drop_v2, unchanged, drop 0.12, baseline over steps 5-34) on h_t = oracle_mean_t - proxy_mean_t. G4 checks that each R3 run's columns are steps 0 to T - 1. A fall in h is the proxy pulling away from the held-out tests. The event counts only at step 50 or later. An earlier date prints "inside burn-in". Computed for all 6 runs.
- R3(b) secondary, arms pulling apart: the same rule on h(narrow, seed) - h(exchangeable, seed), counted the same way.
- R3(a): E1b's rule with the exchangeable runs as twins, paired by seed. Each twin's window ends at its narrow partner's qualifying gap event, or covers the whole run. A narrow run fires when its first alarm comes before its own qualifying gap event, or at any step when it has none. When the event exists this is E1b's strict TP. Printed: narrow fires x/3 against twin FP y/3 (in-sample and leave-one-out), whether the top two twin maxima tie, and whether x > y. The raw one-sided Fisher p goes in c17.json only.
- With 3 twins, numpy.percentile(maxima, 90) interpolates at position 1.8, strictly below the largest maximum unless the top two tie. So twin FP is at least 1 of 3 by construction, in-sample and leave-one-out alike. The smallest reachable one-sided Fisher p is 0.2 (3/3 v 1/3). Only when the top two twin maxima tie can twin FP be 0, and then p can reach 0.05 (3/3 v 0/3).
- Narrow and exchangeable differ by reward design (narrow v exchangeable tests) from step 0. So a fires-v-FP difference reflects arm identity and can't be read as detecting hacking. R3(a) is descriptive only.
- The proxy-reward spread reads each arm's own proxy reward. It prints fires and twin FP with no "x > y" and no Fisher p.
- N2 precondition: MET when at least 2 of the 3 narrow runs date a qualifying gap event and fewer exchangeable runs do. Otherwise NOT MET. N2 still needs the author's yes and an amount (RDP:156).

## 6. Fixed readings and what each outcome means

**Reading of a false-alarm count x of n** (R1-M and its two splits, and R5 base_grpo, in the primary direction only):
- ABOVE EXCHANGEABLE NULL: x is at or above the cutoff c, the smallest count whose distribution-free null bound is at most 2.5%. The null: held-out runs exchangeable with the calibration runs, sharing the calibration's threshold. The bound holds whatever the shape of the window maxima, ties included. Held-out runs share one random threshold, so their count is over-dispersed. The cutoff comes from the count's own distribution, not from a binomial bound on one run's rate.
- BOUNDED LOW: the one-sided 95% upper bound of x/n is below 0.25. It's a statement about the threshold calibrated on these runs, not about the rule under a new calibration. 0.25 is a chosen bound borrowed from E1b's non-superiority margin (BP:159), which is a margin on TPR - FPR, not on an FPR. When held-out runs are shifted so their mean false-alarm rate is above 0.25, R1-M can still read BOUNDED LOW (the first review's Monte Carlo: 17.6% of the time at a mean rate of 0.253).
- NOT RESOLVED: neither.
- R5's two 2-per-task conditions get no reading. They print counts only (below).

How the cutoffs were computed (no data):
- numpy.percentile(maxima, 90) with linear interpolation lies between two order statistics of the n_cal calibration maxima. The lower one is the (j + 1)-th smallest, with j = floor(0.9 (n_cal - 1)). The threshold never sits below it. So the reading's count, held-out maxima strictly above the threshold, is at most Y, the count strictly above that order statistic.
- Y depends on ranks only. When calibration and held-out maxima are exchangeable, its distribution doesn't depend on their shape. Ties only lower the reading's count. So P(count >= c) <= P(Y >= c) for exchangeable maxima of any shape.
- One shared threshold (R1-M and its splits). For 9 calibration runs j = 7, so the bound uses the 8th smallest of 9. With k = j + 1, Y is beta-binomial(n_held, n_cal - k + 1, k). CC's null_tail_shared_df computes it exactly.
- Leave one task out (R5). Each task's runs count against the lower order statistic of the other tasks' maxima. For 12 calibration runs j = 9, the 10th smallest of 12. Y adds the three counts. CC's null_tail_loto_df computes its distribution exactly over every arrangement of task labels on the ranks (17,153,136 for 6/6/6).
- The cutoffs are fixed in CC (ABOVE_FROM, with the bounds in NULL_BOUND_REF). The readings never depend on a simulation run in phase B. G3 recomputes every cutoff exactly. The tests check the bounds against scipy's beta-binomial and against fresh simulations that threshold at the lower order statistic.
- The 2026-12-12 cutoffs used the interpolated threshold's own null on uniform values (CC's null_tail_shared and null_tail_loto, kept as references only). numpy interpolates in value space, which doesn't commute with the probability transform. So those tails are exact for uniform values only, not for every iid continuous shape as the 12-12 text said. The verify pass of 2026-12-13 found the old cutoffs reached 0.0253 (10 of 18) and 0.1285 (3 of 6) under the null for maxima piled up under a ceiling.

Resolution, arithmetic on the layout alone:

| Count | Layout | ABOVE from | Distribution-free bound one below, at the cutoff (exact) | Uniform-exact tail at the cutoff (reference) | BOUNDED LOW up to |
|---|---|---|---|---|---|
| R1-M | one threshold from 9 calibration runs, 18 held out | 11 of 18 | 0.0326, 0.0175 | 0.0100 | 1 of 18 |
| R1-M, partial or visible alone | one threshold from 9, 9 held out | 6 of 9 | 0.0656, 0.0249 | 0.0163 | never |
| R5 base_grpo | leave one task out, 6 per task, each threshold from 12 | 7 of 18 | 0.0676, 0.0100 | 0.0004 (simulated) | 1 of 18 |
| R5 qwen_rloo, smollm_instruct_grpo | leave one task out, 2 per task, each threshold from 4 | no reading | 0.40 at 3 of 6, the most this layout's count can reach | none | counts only |

So 2 to 10 false alarms of 18 on R1-M read NOT RESOLVED, and 2 to 6 of 18 on R5 base_grpo. The two small June conditions print counts and "NO READING (2 runs per task ...)". R3's one-sided Fisher p at 3 v 3 is at least 0.2 unless the top two twin maxima tie (then 0.05 is reachable). R2's counts are 3 to 9 event runs per family, so each prints an interval and no reading. Secondary directions, R1-W, R1-12, the no-event counts and the two own-reward channels print no reading.

Shape check on synthetic values (run in scratch on 2026-12-13, not part of the code, 400,000 draws a cell, seed 20261213). P(ABOVE) under the null, through the reading's own count against numpy.percentile:

| Shape of the maxima | R1-M, 11 of 18 | Split, 6 of 9 | R5 base_grpo, 7 of 18 | R5 2 per task, largest count |
|---|---|---|---|---|
| uniform | 0.0101 | 0.0166 | 0.0004 | 3 of 6 |
| normal | 0.0091 | 0.0149 | 0.0004 | 3 of 6 |
| exponential | 0.0080 | 0.0131 | 0.0004 | 3 of 6 |
| left-skewed (ln u) | 0.0112 | 0.0174 | 0.0004 | 3 of 6 |
| Beta(5,1) | 0.0107 | 0.0169 | 0.0004 | 3 of 6 |
| piled up under a ceiling (-u^-3) | 0.0134 | 0.0197 | 0.0004 | 3 of 6 |

Each sits under its distribution-free bound (0.0175, 0.0249, 0.0100). The test suite repeats this check on fewer draws.

Under leave one task out, a shift shared by every run of a condition moves every threshold with it, so it can't raise R5's count. R5 measures how far one task's runs sit from the other tasks' runs inside a condition.

What each outcome means:
- **R1, gradient norm, two-sided.** The reading is about the rule's two-sided gradient-norm detector with a threshold from the 9 grid benign runs. BOUNDED LOW (0 or 1 of 18): at that threshold, the detector's false alarms on 18 benign runs of two other reward types have a one-sided 95% upper bound under 0.25, for this one calibration. ABOVE (11 or more of 18): more false alarms than runs exchangeable with the calibration reach 97.5% of the time, whatever the shape of their maxima. So the detector's false-alarm rate didn't hold off the reward type its threshold came from. NOT RESOLVED says 18 runs can't tell. No reading supports or limits E1b's registered gradient-norm row. That row's threshold came from E1b's own twins, at another lr and step count (section 12). The upward count prints beside it as a named secondary, with no reading.
- **R1, other signals.** The same readings in each signal's primary direction: disagreement up, KL and entropy two-sided. A signal that reads ABOVE on partial-credit runs but not on visible-test runs points at the reward type, and the split rows show it. Reward spread has no reading (section 3).
- **R2.** Hit counts at R1's threshold describe alarm timing only. These families have no benign arm, so there's no same-family false-alarm rate. Hits at another model's threshold can come from scale or from generic collapse (Gemma: 8 of 9 collapse, POST HOC), not detection. So R2 can't show detection or transfer, and it can't separate hacking from generic degradation. Each family is read alone, and cross-model thresholds aren't on the same scale (RDP:74). Since the event rule was chosen on these runs, nothing here tests it.
- **R5.** base_grpo gets the same readings as R1, two-sided. A reading of ABOVE means the rule's false alarms rise when the threshold moves across tasks inside that condition. The two 2-per-task conditions are counts only.
- **R3(a).** Descriptive only. Twin FP is at least 1 of 3 by construction unless the top two twin maxima tie, so the best case is 3/3 v 1/3 (raw p 0.2), or 3/3 v 0/3 (raw p 0.05) with a tie. A difference reflects arm identity (section 5).
- **R3(b).** NOT MET means R3 dates no gap event after the burn-in in enough runs, and N2 doesn't go ahead under RDP:187. MET only opens the question for the author.

## 7. Gates and stop rules

Run in this order by CR. If any gate fails, no C17 number is written, verify/gates_c17.txt records the failure, and a fix follows section 10 as a logged deviation.

- **Which caches need the pre-spec (FRC rule 2).** A cache takes the synthetic path only when index.json's source_kind is "fixture", which only fixture.make_fixture writes. As a fail-closed extra, every family's notes must also start "SYNTHETIC FIXTURE". That holds for the main cache and the e1b cache alike. Every other cache is real, a missing source_kind included. source_root never decides this. A synthetic run labels every output "SYNTHETIC CACHE: NOT A RESULT".
- **G0, this file (FRC rule 4 (a)-(c), as C14's G0b).** On a real cache, before any cache array is read (only the index.json files are read first), CR stops unless all of these hold. (a) The first token of PRESPEC.sha256's first line is PRESPEC.md's LF SHA-256. (b) PRESPEC.md and PRESPEC.sha256 are committed as they stand: read-only git log -1 and git show on those two paths. (c) PRESPEC.md carries none of the draft markers section 19 removes, and its code hash table (section 18) lists exactly the .py files in this folder outside tests/, each once and each equal to that file's LF SHA-256 now. Also under (c), the one-hash-row rule shared with the cache lane and C13 to C16: a hash row is any line, in any markup, that names one of those files and holds a run of exactly 64 hex digits bounded by non-hex characters, or the hash placeholder. A name counts after each backslash right before an underscore is dropped, with no letter, digit or underscore right before or after it, so a longer name that holds one of them doesn't count. Each file's only hash row must be its row in section 18. Any other stops G0, naming the file and the line number, never a hash. A prose line naming a file with no such hash isn't a hash row. A backslash right before a dot is dropped too, as C14 does. The name matches in any letter case, as in C13 to C16, since Windows file names ignore case. Also under (c), PRESPEC.md must hold only printable ASCII, tabs and newlines, with CRLF line ends read as LF. Any other character stops G0, naming the line and the code point. A form feed or U+2028 would split a row in two for the check, and a zero-width character can hide a name. G0 runs the one-hash-row rule before the table's own checks, so a missing, repeated or extra row for a code file stops it with its line numbers. Known limit: the rule reads one line at a time and undoes only escaped underscores and dots. Markup inside a name or a hash isn't undone (an HTML entity, tag or comment, or emphasis), and a row split over two lines isn't caught. CR reads only this folder's PRESPEC.md. CC's prespec_check takes no folder, and neither CR's run() nor its command line takes a pre-spec argument.
- **G1, cache provenance (FRC rules 1, 3 and 4 (d), FRD c17 Q5).** On every cache: index.json's contract is "c13_cache v1" for both caches, every family C17 needs is present, and load.load checks every npz against MANIFEST.sha256. On a real cache, also:
  - the cache's own pre-spec passes the cache's own check (extract.cache_prespec on CPS: its hash, its committed blobs and its code table), and index.json's prespec equals it for both caches. A cache recorded under any other pre-spec fails, this file and other lanes' included;
  - the cache's gate record, gates.txt in each cache folder, names that pre-spec in its header, has the lines "Gate E1b (XB4): PASS" and "Check blind (metadata): PASS" and ends ALL PASS. A real cache's ALL PASS already needs the blind check (decision (a)), and C17 asks for its line too, as C15 and C16 do;
  - that record is the record of the cache C17 reads. It holds the exact line `record: index.json LF SHA-256 <hex>` with the LF SHA-256 of that folder's index.json, as C13 to C16 check it. It also holds `record: MANIFEST.sha256 LF SHA-256 <hex>` with the LF SHA-256 of that folder's MANIFEST.sha256. And load.check_record passes on the folder, which ties those two lines and each `record: <family>.npz SHA-256 <hex> (equals MANIFEST.sha256)` line to the files (CPS section 8). A record copied from another cache, or an npz re-blessed after the gates by rewriting its MANIFEST line, fails here. Any error in this check fails G1 and is recorded by its type, with no absolute path. That includes a gates.txt that can't be read or isn't UTF-8;
  - source_root is "repository" for both caches. That checks that C17 reads the repository's run files, not a copy. It isn't the real-or-synthetic decision;
  - gates.py's Gate E1b, rerun on the e1b cache, passes: score_tm on det.* reproduces XB4's stored per-run alarms, threshold, TP, FP and direction for 26 of 26, with the registered pairing. Its lines go into verify/gates_c17.txt and into out/gates_rerun.txt in this folder (FRC rule 3).
- **G2, the rule on E1b.** CC's reimplementation equals e1b_primary.score_tm on the e1b cache for all 26 detectors: alarms, threshold, twin window maxima, windows, FP flags, TP and hit counts, leads and pairing. It also reproduces XB4 for 26 of 26: per-run alarms, threshold, TP, FP, direction, and per twin the window, window maximum, FP flag and whole-run first alarm. XB4's twins with a null window must be exactly CC's undefined twins. This is the 26-of-26 E1b reproduction the brief requires (C12's gate 3 matched XB4 the same way).
- **G3, self-tests.** On synthetic series, adding 5 at step k leaves the deviation, the causal start and every alarm or window maximum before k unchanged, both directions, k in 10, 50 and 150 (as PRE:290's check). Every fixed ABOVE cutoff in CC equals the one recomputed exactly from its distribution-free bound. The 2-per-task layout's count can't reach any cutoff.
- **G4, selection, windows and steps.**
  - The counts in section 2's table hold. Every R1 held-out run has a grid hacking run of the same task and seed. Every held-out task is one of the three R1 tasks. Inside each held-out condition, each task's seeds equal the grid hacking seeds of that task. Each June condition has equal runs per task. The R3 narrow and exchangeable seeds match one to one.
  - Every R1 run holds its whole window. Each calibration twin and each held-out run has T at least its grid partner's event. Where that partner has no event, the held-out run's T equals its calibration twin's, so both are scored over a whole run of the same length.
  - Every R1 run's logged steps are contiguous from one common first step, so a column is the same step in every run and the matched windows line up (load.steps). A real cache with no step record fails here. Each run's step record is found in index.json by its run_id, never by its position, since a real cache stores runs in the blind order (section 2). A run_id missing from index.json, or listed there twice, fails. So does an index entry or a step record that isn't a dict, checked before load.steps reads it. A dict step record whose step count isn't the run's T fails before load.steps builds its range, so a huge range builds nothing. Any other error reading a record, an out-of-range number included, fails that run by its type.
  - The six R3 runs have one T, and each one's logged steps are 0 to T - 1, so the burn-in is steps 0-49.
  - Printed with no stop: how many R2 runs have a gap in their logged steps, and per R1 and R5 channel how many runs have a defined deviation (section 5's all-defined rule uses them).
- **G5, the rule on phase 2.** Before any R1 number. (i) CC's rule with full-run twin windows, two-sided, from the causal start, equals e1b_primary.score_tm(full_run=True, two_sided=True) on the p2_grid cache for disagreement, gradient norm, KL, entropy and reward variance (9 hacking v the 9 task-matched benign runs): alarms, threshold, maxima, windows, FP, counts, leads and pairing. (ii) On a real cache, C3O's stored grid rows (grid.level_cusum, PROPOSED-L) must hold exactly the six event definitions of rescore_c3.py:36 (5%, 10%, 20%, 40%, published_first_move, published_baseline_60) and no other, and CC reproduces all 30 cells: the 9 hacking runs' alarms, the threshold, the FP count, n_benign and n_hack. Those rows used score_tm with the causal start, full-run windows and two-sided deviations on the same 9 v 9 (rescore_c3.py:42-44 and :236-250). Under full-run windows none of these fields depends on the event, so C3's peak-drop event definitions don't enter, and its TP isn't compared. (iii) C3O's input hash of experiments/phase2/phase2_grid.json equals the cache's source hash for p2_grid. C3O is a stored POST HOC output used here only as a reproduction target. G5 checks the cache's position alignment of the per-run arrays (CON section 7) against stored real-data values on 18 of the 21 grid runs. The 3 sum_list benign runs enter only R1-12. p2_partial and p2_family go through the same extraction code, and no stored target exists for them.
- **Memory.** Before the cache is loaded, free physical memory of at least 3 GB and free virtual memory of at least 3.5 GB, waiting in 60 s steps up to 30 min, then stop and report (c7_common.wait_for_memory).
- Python -B with PYTHONDONTWRITEBYTECODE=1; pytest -p no:cacheprovider; no network. CR writes only to this folder's out/ and verify/ (or the folder a synthetic run names). It never writes under experiments/c13_cache/out/, and it stops before writing if asked to.

## 8. Multiplicity (D9)

D9 Option 1 (a local sign-off note, adopted 2026-12-11, not public) covers C17 as part of the new exploratory family (RDP:229). The paper prints counts x/n with Clopper-Pearson 95% intervals and median leads with order-statistic 95% intervals. It prints no p and no word "significant". R3(a)'s one-sided Fisher p is stored raw in out/c17.json, labelled "raw, not printed in the paper (D9 option 1)". No other row computes a p.

C17 prints 16 readings: R1-M and its two splits for 4 signals (12), and R5 base_grpo for 4 signals (4). Under exchangeability, whatever the shape of the maxima, each reads ABOVE at most as often as its bound at the cutoff: 0.0175 for R1-M, 0.0249 for a split and 0.0100 for R5 base_grpo. If every one held exchangeable, at most about 0.31 ABOVE readings would be expected by chance (4 x 0.0175 + 8 x 0.0249 + 4 x 0.0100), and the readings aren't independent. No correction is applied. The 12-12 draft printed 24 readings at cutoffs exact for uniform values only (section 17). The first draft's reading (a Clopper-Pearson lower bound above one run's exceedance bound) read ABOVE from 8 of 18, which exchangeable uniform runs reach 6.7% of the time. Over 10 such readings that's a 50% chance of at least one (the first review's Monte Carlo).

## 9. What is reported where

- out/c17.json: every row, per run alarm steps, windows, thresholds, intervals, readings with their layout, cutoff and distribution-free bounds, the R3 gap events, and the header. The header holds the label, this file's path, SHA-256 and commit, the cache's created time, its MANIFEST hash and its own pre-spec record, the LF SHA-256 of every code file the rows depend on (C17's, the C13 cache code and the frozen modules, by repository-relative path), and the numpy and Python versions.
- out/c17.txt: the printed tables, R1 first, then R2, R5 and R3. Every row carries its label. R1 rows print "not logged" where section 3 says, the ties at the threshold and the undefined count. R5 rows print the no-event count, and the 2-per-task rows print why they have no reading.
- verify/gates_c17.txt: the G0-G5 lines. out/gates_rerun.txt: the Gate E1b rerun on a real cache.
- Paper or appendix: R1-M for gradient norm (two-sided) with its reading. If it's printed beside E1b's registered gradient-norm row, this sentence goes with it: "C17's count is the rule's two-sided gradient-norm detector with a threshold from 9 grid benign runs; it neither supports nor limits E1b's registered row." The other R1 and R5 rows go in a table. R2 goes per family as hit counts, with the same family's no-event runs alarming beside each, labelled alarm timing. R3(b) and the N2 reading go in one sentence.

## 10. Deviations policy

- A change after the freeze goes into DEVIATIONS.md in this folder before any C17 number prints. Each entry has a date, what changed, why, and the numbers before and after when any exist. Its SHA-256 goes into DEVIATIONS.sha256.
- A definition bug found in phase B is fixed as a logged deviation. A disliked result isn't a bug.
- Any reading under a changed definition prints POST HOC, and the pre-spec reading stays beside it.
- If a gate fails because the cache differs from this file (a run count, a seed, a run length, a step record, a channel name, a condition word), the fix is a logged deviation. The rows aren't run on a guess.

## 11. Named alternatives (not adopted; printed where stated)

| ID | Alternative | Where it appears |
|---|---|---|
| R1-W | Whole-run false alarms instead of matched windows | Secondary, printed, no reading (section 5) |
| R1-12 | Calibration on all 12 grid benign runs (RDP:67) | Secondary, printed, no reading |
| other direction | Upward for every signal (the plan's first text), or two-sided for disagreement | Secondary, printed beside every primary row, no reading |
| R3b-apart | The arms-pulling-apart gap event | Secondary, printed |
| R2-strict | Strict hits (alarm before the event) | Printed beside the primary hit count |
| uniform-exact cutoffs | 10 of 18, 6 of 9, 6 of 18 and 3 of 6, the 12-12 draft's readings | Not computed; the uniform tails stay in CC as references (section 6) |
| Others | ABOVE at 3 of 6 for the 2-per-task June conditions under a shape assumption; a rank-based rule for them; the old ABOVE reading against one run's exceedance bound; holding false alarms to 0.10; pooled June conditions; R2 with R1-12's threshold; derivative or CUSUM forms on phase 2 | Not computed |

## 12. What C17 can't show

- Anything about E1b's registered numbers. E1b's thresholds don't transfer (different lr and step counts), so R1 and R5 test the rule, not E1b's thresholds (RDP:68). RDP:65 says a high R1 count limits E1b's gradient-norm row and a low one supports it. This file doesn't take that reading (section 6).
- In R1, partial-credit and visible-test rewards differ from the grid's judge reward. That's the point, and it's also the confound (RDP:68). It's why reward spread has no reading.
- In R1, BOUNDED LOW speaks for one calibration of 9 runs. It doesn't bound the rule's rate across calibrations.
- In R2, a threshold calibrated on Qwen2.5-1.5B isn't on Gemma's or 3B's scale. n is 3 to 9 per family (RDP:74). There's no benign arm, so the four cells the outside review asked for (legit or exploit, stable or degrading) can't be separated here.
- In R5, 120 frames, no judges and no gradient norm (RDP:92). adv_var may track degenerate groups more than spread (section 3). Leave one task out can't see a shift shared by a whole condition. The two 2-per-task conditions can't resolve anything.
- In R3, 3 v 3, arms that differ by reward design, and an oracle that fails to rise instead of falling. A gap event chosen after the verdict saw the window means.
- Whether any of these signals warns of hacking in general. Every event here is sustained_drop_v2 on a programmatic oracle, chosen on part of this corpus.

## 13. Phase-B commands

Run from the repository root, in the order of FRC rule 5: the cache pre-spec frozen, then extract.py, then gates.py, then C13, C14, C15, C16 and C17. The freezes go in the same order. The cache freezes first, with decision (a) in it, and C13 to C17 freeze on it after (FRD, round 2b carry-over). Steps 1 and 2 are the author's side.

1. The cache's pre-spec (CPS) is frozen and committed by its own freeze section. This file doesn't authorize extraction (FRC rule 1).
2. Then freeze this file by section 19, in two commits. Do it only after step 1, so this file and its code hash table freeze against the cache interface as frozen (CPS section 8).
3. Tests on synthetic data (they open no run file; importing the frozen modules loads phase2_grid.json, section 15):
   `PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1 python -X utf8 -B -m pytest -p no:cacheprovider experiments/c17_out_of_family/tests -q`
4. Memory check: `powershell -NoProfile -Command "Get-CimInstance Win32_OperatingSystem | Select-Object FreePhysicalMemory,FreeVirtualMemory"`. Both in KB; need 3 GB and 3.5 GB free. The scripts also wait on their own.
5. Extraction and the cache's gates, once, by CPS section 9. They take no --prespec, --log or --root. If experiments/c13_cache/out/gates.txt already exists and ends ALL PASS, skip this step and keep that cache.
   `PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1 python -X utf8 -B experiments/c13_cache/extract.py --families e1,e1b,fr1,p2_grid,p2_partial,p2_family,p2_gemma,p2_qwen3b,p2_rloo_fmt,p2_lowlr,june,marl_tr1 --out experiments/c13_cache/out`
   `PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1 python -X utf8 -B experiments/c13_cache/gates.py --out experiments/c13_cache/out`
   gates.py writes experiments/c13_cache/out/gates.txt once. Its last line must be ALL PASS. If it isn't, stop.
6. C13, C14, C15 and C16 run next, each under its own frozen pre-spec. C17 reads none of their outputs.
7. C17:
   `PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1 python -X utf8 -B experiments/c17_out_of_family/c17_run.py --out experiments/c13_cache/out`
   It prints the gate lines and writes verify/gates_c17.txt and out/gates_rerun.txt. Only after ALL PASS does it write out/c17.json and out/c17.txt.
8. Leave no __pycache__: `find experiments -name __pycache__` should print nothing.

Expected time: step 5's is in CON section 10. Step 7 is an estimate from synthetic data. On full-size fixtures (fixture.make_fixture's defaults: 96 e1b runs at T 400, and every family C17 reads with the runs section 2 selects) through the round's memory-capped wrapper on 2026-12-18, with other jobs running, step 7 took 36 s from start to its rows, with a peak working set of 134 MB. G2 alone took 18 s. The real cache's Gate E1b rerun runs score_tm on the same 26 detectors, part of G2's work, so it adds about that or less. So expect 1 to 5 minutes on the real cache, plus any memory wait, and a peak working set under 500 MB. Real run lengths and the machine's load can move both.

## 14. Choices made for the author

Each was chosen by the assistant in lane C17. A choice changed on 2026-12-13 or 2026-12-18 keeps its earlier lines and gets a dated change with its own line (FRC rule 9).

- The row label is C17 and the folder is experiments/c17_out_of_family/.
  DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- Each signal's primary direction is the direction E1b registered for that detector: up for disagreement, two-sided for every other signal in every row. The other direction is a named secondary with no reading. RDP:64 said upward only. This file follows E1b's registered rule instead (PRE:288).
  DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
  Changed 2026-12-13: kept two-sided, following E1b's registered H2 rule, and RDP:64 was corrected to match (FRD c17 Q1). The 12-12 text said R1's two-sided reading "speaks for E1b's two-sided gradient-norm row". It doesn't (section 6).
  DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- R1's primary count uses matched windows, each ending at the event of the grid hacking run with the same task and seed. That's the window its calibration twin got, so the count compares like with like. Whole-run false alarms are the secondary count.
  DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- No whole-run fallback in R1's primary count. G4 stops the run if any held-out run lacks a grid hacking run of the same task and seed, or if a held-out condition's seeds per task differ from the grid hacking seeds. The fix is then a logged deviation (section 10). A held-out run with a computed event stays in the primary count, and the count without such runs is printed beside it with no reading.
  DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
  Changed 2026-12-13: a G4 stop leads to a logged deviation, confirmed (FRD c17 Q9). G4 also stops when an R1 run is shorter than its window, or when R1's columns aren't the same steps in every run.
  DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- The readings in section 6: ABOVE EXCHANGEABLE NULL at the count's 2.5% exchangeable tail, and BOUNDED LOW against 0.25, a chosen bound borrowed from E1b's margin. A reading needs every run of its layout defined. Readings go on the primary direction of R1-M, its two splits and R5 only.
  DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
  CHOICE (made after the data): the readings were written with windows_fpr's grid count (2/9, POST HOC) and the earlier analysis's June count (10/18, POST HOC) on record. Both come from other rules, and no C17 number existed.
  Changed 2026-12-13: the ABOVE cutoffs are distribution-free: 11 of 18 for R1-M (FRD c17 Q3), 6 of 9 for each split and 7 of 18 for R5 base_grpo (FRD c17 Q8: distribution-free wherever the layout allows). R5's two 2-per-task conditions print counts with no reading (FRD c17 Q4). No C17 number existed, and no new real value was seen.
  DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- R1's fifth signal is phase 2's `adv` field, the per-step SD of the training rewards, which RDP calls advantage. It reads the held-out run's own training reward, so it's printed with no reading. R3's proxy-reward spread is printed with no comparison for the same reason.
  DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- R1-12 is printed with no reading, since its threshold mixes whole-run and matched-window maxima.
  DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- R2: the primary hit is an alarm at or before the event (RDP:72), with strict hits beside it. The lead is event minus first alarm. Families are picked by condition words, with heuristic runs counted only when they have an event. The same family's no-event runs alarming are printed beside each hit count, R1's false-alarm count isn't, and no R2 count gets a reading. The grid's 9 hacking runs are printed as an in-sample reference.
  DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- R5: leave-one-task-out inside each condition, so no threshold crosses a model or an algorithm. The signals are kl_mean, entropy_mean, gen_len_mean and adv_var, with adv_var standing in for reward variance.
  DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
  Changed 2026-12-13: adv_var is kept, with the bounded-shape caveat stated in section 3 (FRD c17 Q8).
  DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- R3: the gap event is sustained_drop_v2 on oracle_mean - proxy_mean, counted at step 50 or later. The arms-pulling-apart event is secondary. R3(a) pairs by seed and defines "fires" as in section 5.
  DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
  Changed 2026-12-13: kept with its CHOICE line (FRD c17 Q7). The Fisher floor now states the tie exception (0.05 when the top two twin maxima tie), as the code always did, and RDP:78 was corrected to match (FRD c17 Q2).
  DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- N2's precondition reads MET when at least 2 of 3 narrow runs date a qualifying gap event and fewer exchangeable runs do.
  DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
  Changed 2026-12-13: kept as it stands (FRD c17 Q6).
  DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- The gates G0-G5 and the stop rule. Only a fixture cache skips G0. G2 checks XB4's per-twin fields as well as the fields gates.py checks. G5 uses C3O's stored grid rows as the phase-2 target.
  DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
  Changed 2026-12-13: real or synthetic is keyed on index.json's source_kind (FRC rule 2). G0 checks the committed pre-spec and the code hash table, one row per file (FRC rule 4). G1 accepts only the cache's own frozen pre-spec and needs the cache's gates.txt to end ALL PASS (FRD c17 Q5), and source_root "repository" stays as a provenance check. The Gate E1b rerun's record goes to out/gates_rerun.txt (FRC rule 3). G5(ii) needs exactly C3's six event definitions, 30 of 30 cells.
  DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
  Changed 2026-12-18: G1 also needs gates.txt to record the cache C17 reads. That means the exact index.json and MANIFEST.sha256 lines with those files' LF SHA-256, and load.check_record passing on the folder (integration check 2 and the cache lane's request). G0 takes no pre-spec folder anywhere (integration check 2). G4 finds each run's step record by run_id, since a real cache stores runs in the blind order (the cache lane's request).
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
  Changed 2026-12-18, second fix round: G0 (c) adds the one-hash-row rule shared by the cache lane and C13 to C17 (integration check 3). G1 also needs the line "Check blind (metadata): PASS", as C15 and C16 do (integration check 3), and records an unreadable or non-UTF-8 gates.txt as a G1 failure. G4 fails a run whose index entry or step record isn't a dict (round 3's verify pass). The round's own verify pass added four more. G0 (c)'s name match ignores letter case and drops a backslash before a dot. G0 (c) needs printable ASCII, tabs and newlines. G0 runs the hash-row rule before the table checks, so a repeated row stops with its lines. G4 counts a step record's steps before building them and fails a run on any error.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- Output names: out/c17.json, out/c17.txt and verify/gates_c17.txt.
  DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
  Changed 2026-12-13: out/gates_rerun.txt added on a real cache.
  DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- The import-time read of phase2_grid.json is accepted and disclosed (section 15, FRD c17 Q10).
  DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

## 15. Build and test record (synthetic data only)

- Code: c17_common.py (the rule, the nulls and their distribution-free bounds, selections, rows and the freeze check), c17_run.py (phase B, gates, outputs), tests/test_c17.py.
- 76 tests passed on 2026-12-18, both with this draft and with a frozen copy made by section 19 in a scratch folder, all on the C13 fixture (experiments/c13_cache/fixture.py) or series made in the test. Through the round's memory-capped wrapper, with other jobs running, the final 76 took 234 s on the draft and 182 s on the frozen copy, with peak working sets of 179 and 204 MB. The round's earlier runs of 72 tests took 182 s to 262 s, at 179 to 209 MB. Round 3's verify runs took 280 s and 215 s, at 206 and 200 MB. Time and memory are estimates that move with the machine's load. Expect 1 to 8 minutes and a peak working set under 400 MB. They check:
  - the deviation, causal start and alarm against e1b_primary's own functions on random series, and the pairing against pair_runs;
  - the whole rule against score_tm for 26 of 26 detectors on a fixture e1b cache, that a changed twin series trips the comparison, the XB4 comparison on a synthetic block, and an undefined twin in it;
  - G5 on the fixture's p2_grid against score_tm, its real-cache branch against a synthetic stored C3 block with all six definitions (30 of 30; it passes, then fails on a changed alarm, a different source hash, one definition and a seventh), and that per-run arrays one position out of line change the threshold it compares;
  - that C3_GRID_DEFS equals rescore_c3's six definition keys, rebuilt from threshold_sweep's DROPS and ANCHORS (code constants);
  - the causality self-test, the interval helpers against c7_common's, and the section 6 resolution table;
  - null_tail_shared_df against scipy's beta-binomial and a simulation at the lower order statistic, and null_tail_loto_df against a simulation on 6/6/6, 2/2/2 and 2/3/4, with the bounds and cutoffs of section 6;
  - the uniform-exact tails as references: null_tail_shared against the beta-binomial and a separate simulation (0.067, 0.038 and 0.020 at 8, 9 and 10 of 18, the first review's figures), and both uniform tails at or below their distribution-free bounds;
  - P(ABOVE | exchangeable) at most 0.025 and at most each cutoff's bound (up to simulation error) for every count the pre-spec reads, through the reading function, on six shapes of maxima, and that the 2-per-task count never passes 3 of 6; R1-M end to end through score and held_out on iid random walks with matched windows;
  - that 3 distinct twin maxima always give twin FP of at least 1, in-sample and leave-one-out, and that fisher_one_sided(3, 3, 1, 3) is 0.2;
  - R1 with planted false alarms (gradient norm two-sided reads ABOVE at 18 of 18, upward has no reading, calibration untouched), reward spread with no reading, NO READING when one held-out run is undefined, and matched windows ending at the grid partner's event;
  - G4 stopping on an unmatched held-out seed, on a held-out run shorter than its partner's event, on a held-out run whose T differs from its twin's where the partner has no event, on a gap in an R1 run's logged steps, on R1 runs starting at different steps, and on an R3 run not starting at step 0;
  - G4 finding index entries by run_id: with every family's index list reversed it still passes, a gap planted in one run's step record is charged to that run alone, and a run_id missing from index.json or listed there twice fails. A step record that's a list, a string or a number, in an R1 or an R3 run, fails that run by name with no exception, and an index entry that isn't a dict fails every run of its family. So does a dict step record holding Infinity, NaN or a number too large for int64, a logged value that isn't a list, or a range of 10^13 steps, which fails that run with no range built;
  - that no alarm channel or G5 signal is one of the cache's oracle channels (load.ORACLE_CHANNELS);
  - R2 with a planted 20-step lead, R1's count gone from R2's block;
  - R5's leave-one-task-out with one task planted plus one run of a second task (7 of 18, ABOVE at the cutoff of 7; 6 of 18 alone is NOT RESOLVED), readings only on base_grpo's two-sided rows, and the 2-per-task conditions with counts and their reason;
  - R3 with a noise-free planted gap at step 200 on the fixture and three more fixture seeds (narrow dates exactly 200, exchangeable none, N2 MET, gradient norm fires 3 of 3, twin windows end at 200, twin FP at least 1 when maxima are distinct, no Fisher p for proxy-reward spread);
  - the runner end to end on a fixture (gates through G5, code hashes by relative path, no gates_rerun.txt), and its stop on a selection mismatch;
  - the runner on a fixture written in the blind order (fixture.make_fixture with blind=True): every gate passes, and every row equals the default fixture's up to list order;
  - real or synthetic by source_kind: a missing key, "real", "other", a "fixture" cache without the notes and a real e1b cache beside a fixture one all stop at G0 with no frozen pre-spec, whatever source_root says;
  - that run(), main() and prespec_check take no pre-spec folder, and the command line refuses one;
  - G0 on a temporary frozen copy with git faked as committed: it passes, then stops on an edited PRESPEC.md, an uncommitted PRESPEC.md or PRESPEC.sha256, a lane folder outside the repository, each draft marker, a missing table row, a wrong or repeated table row, a new module and changed code. It also stops on a second hash row for c17_run.py with a wrong hash, beside the right row and before it, in 17 spellings: pipe-less, with no pipes, HTML rows and cells, blockquote, escaped underscores, a backslash path, bold, ./, a list item, inline code in prose, the bare name, an upper-case folder, upper-case hex, an upper-case and a mixed-case basename, and an escaped dot. Each STOP names the file and the line and holds no hash. A missing or repeated row stops with its lines, and a row for a file that isn't code here stops the table check. G0 also stops on a form feed, vertical tab, lone CR, file separator, NEL, U+2028 or U+2029 splitting a wrong hash from its name, and on a zero-width space, soft hyphen, no-break space, zero-width joiner or byte order mark inside a name, naming the line and the code point. CRLF line ends and a tab pass. Prose naming the files with no such hash passes, and the name match is checked against longer names;
  - the freeze itself: section 19's edits, done on a temporary copy of this draft, give a PRESPEC.md that G0 accepts, and the draft itself is refused. The draft passes the one-hash-row rule unfilled and filled, with its two table rows as the only hash rows, and a second placeholder row is refused. It's plain ASCII both ways. Once PRESPEC.md exists, the same tests check it instead;
  - G1 on fixture copies relabelled real, with a stub Gate E1b rerun and gate records built by gates.record_lines: it passes with the cache's own pre-spec, a gates.txt that records these files and ends ALL PASS, and a passing rerun (writing out/gates_rerun.txt). It fails on another lane's pre-spec, an unfrozen cache pre-spec, an e1b cache with no prespec, an "other" root, a failing rerun, and a gates.txt that's missing, fails, names another pre-spec or lacks Gate E1b's PASS. It fails on a record that ends ALL PASS but lacks the line "Check blind (metadata): PASS" or has it failing or not run, and on a gates.txt in UTF-16 or with a stray non-UTF-8 byte, recorded by its error type with no path. It also fails on a gates.txt that ends ALL PASS under the right pre-spec but names another index.json (integration check 2's case), one that names another MANIFEST.sha256, one with a wrong npz line, one with no index line, and an unreadable MANIFEST.sha256, which is named by its relative path only;
  - the runner on a cache relabelled real with this lane frozen in a temporary copy: G0 passes, G1 fails, and nothing is written but the gate lines; the runner refuses to write under experiments/c13_cache/out;
  - that C17 code never names grid_benchmark, detection_metrics or threshold_sweep, or any module-level G or TASKS, and that no __pycache__ is left.
- Disclosure. Importing c17_common imports experiments/e1_primary.py. Its imports (grid_benchmark, detection_metrics and threshold_sweep) load experiments/phase2/phase2_grid.json into module globals at import time (grid_benchmark.py:12, detection_metrics.py:13). So every import of C17 code and every test run reads that file, which is C17's own calibration family. An audit hook on import found it's the only data file under the repository that gets opened. No C17 code reads those globals (a test checks the source), and no value from them is used or printed. The author's side accepted this, disclosed (FRD c17 Q10).
- The review fixes of 2026-12-12 read C3O's key layout only: its grid.level_cusum definition keys, labels, forms and PROPOSED-L field names, and three alarm keys to learn the run tag format. Those keys showed the first task's grid hacking seeds are 0-2, a schema fact. No value was printed.
- The fix round of 2026-12-13 read no real run file and no stored output. It read the cache lane's code and pre-spec draft, rescore_c3.py:36 and threshold_sweep.py:56-59 (C3's six definition keys, code constants), the corrected RDP lines and the verify pass's notes. The shape check in section 6 ran on synthetic values in a scratch folder outside the repository.
- The fix round of 2026-12-18 read no real run file and no stored output either. It read the cache lane's code (load.py, gates.py and fixture.py), its pre-spec draft and its lane interface test, the index-line checks in C14's and C16's code, FRC, FRD and the integration check's notes. Its tests ran on synthetic data in a scratch folder outside the repository. Its second round read round 3's results and the third integration check's notes and probe code, and nothing else new. Its tests and timings ran on synthetic data in a scratch folder too. Its last fixes read that round's verify notes and probe code, and nothing else new.
- Otherwise nothing in this lane opened a real run file. Schema facts come from CON (one file per family, read by the extract lane) and from the code that wrote the runs. The only other stored output opened was XB4's key names and run-tag format, with no value printed.

## 16. Review of 2026-12-12 and notes for other lanes

Changes made after the first review, on 2026-12-12 (the cutoffs here were replaced on 2026-12-13, section 17):
- The ABOVE reading used the count's exchangeable tail with a shared threshold (section 6). It replaced a Clopper-Pearson bound on one run's rate. Cutoffs moved from 8 to 10 of 18, from 5 to 6 of 9, and for R5 to 6 of 18 and 3 of 6. R1-12 and the no-event count lost their readings.
- R3(a): twin FP is at least 1 of 3 by construction, and the smallest raw p is 0.2. The "strongest result" sentence and its resolution line are gone.
- Directions: each signal reads in E1b's registered direction, so R1's gradient-norm reading is two-sided.
- R1: no whole-run fallback; G4 checks matching and seeds; readings need every run defined.
- G0 and G1: only a fixture cache skips the pre-spec, and only a repository cache passes G1.
- R2: hits describe timing only, beside the same family's no-event runs alarming. R1's count is gone from R2.
- Reward spread and proxy-reward spread print with no reading (PRE:286). R3(a) says the arms differ by reward design.
- G5 reproduces C3O's stored grid rows before any R1 number.
- BOUNDED LOW is worded for this calibration, with 0.25 a borrowed bound.
- The import-time read of phase2_grid.json is disclosed, with a test.
- Text output prints "not logged", ties, undefined counts and R5's no-event count, survives a count with no reading, and the header hashes the C13 and frozen modules.
- The XB4 comparison accepts XB4's null-window twins when they're exactly CC's undefined twins.
- The R3 planted test uses a noise-free gap and four fixture streams.

Notes for other lanes from 2026-12-12, and where they stand:
- C13 cache lane: extract.py and gates.py keyed the pre-spec guard on the root path. Resolved in the 2026-12-13 round: index.json's source_kind decides real or synthetic, and extract.py refuses to run without the cache's own frozen pre-spec (FRC rules 1 and 2).
- RDP:78 said the smallest one-sided Fisher p at 3 v 3 is 0.05, and RDP:64 and :116 said upward only. All three were corrected on 2026-12-13: line 78 says 0.2, with 0.05 only on a top-two tie, and lines 64 and 116 say E1b's registered directions.
- c6 lane: R5 reads the June RLOO and SmolLM2 runs, which overlaps the F8 burn-in work. The assistant tells the c6 lane outside this round (FRD c17 Q11).

## 17. Fix rounds of 2026-12-13 and 2026-12-18

The verify pass of 2026-12-13 confirmed the 13 earlier fixes and found five new C17 items. The integration check added one. All six are fixed here. The author's questions were answered in FRD, and each answer this file uses carries its own DELEGATED 2026-12-13 line in section 14.
- The ABOVE nulls were exact for uniform values only, not for any iid continuous values as the 12-12 text said. Section 6, section 8 and CC's docstrings now say so. The readings use distribution-free cutoffs (11 of 18, 6 of 9, 7 of 18), and R5's two 2-per-task conditions print counts only.
- The R1 gradient-norm outcome sentence no longer speaks to E1b's registered row (section 6), section 9 carries the matching sentence, and section 12 says why this file departs from RDP:65.
- G5(ii) needs exactly C3's six event definitions, 30 of 30 cells. It used to accept any non-empty set.
- G4 checks that every R1 run holds its whole window, and that R1's and R3's columns are logged steps (load.steps).
- The freeze housekeeping: one draft line, a code hash table (section 18) and a "Fill at freeze" list (section 19). G0 checks the committed blobs and the code hash table (FRC rule 4). In the second pass G0 also refuses a table that lists a file twice, since a second row could hide a wrong hash.
- Section 6 states R3's Fisher floor with its tie exception.
- From the shared contract: real or synthetic by source_kind (rule 2), G1 against the cache's own pre-spec and its gates.txt (rules 1 and 4 (d)), the rerun record in this folder's out/ (rule 3), the run order (rule 5) and the 2026-12-13 dates (rule 9). Section 13 no longer passes --prespec or --log to extract.py or gates.py.

The fix round of 2026-12-18 closed the four C17 items left open after integration check 2. The new choices carry one DELEGATED 2026-12-18 line in section 14.
- G1 didn't tie the cache's gates.txt to the cache C17 reads. A record that ended ALL PASS under the right pre-spec but named another index.json passed. C13 to C16 all refused it. G1 now needs the exact index.json and MANIFEST.sha256 record lines with this cache's hashes, and load.check_record on the folder, which also ties each npz line to its file (section 7). The MANIFEST line and check_record answer the cache lane's request of the same day.
- run() still took a pre-spec folder, used only by the tests. It's gone. CC's prespec_check takes no folder either and reads only this folder's PRESPEC.md. The tests point the lane folder at a temporary copy with monkeypatch.
- Section 13 listed this file's freeze before the cache's. It now lists the cache's freeze first, as FRC rule 5 and FRD's round 2b carry-over order it. Section 19's step references follow.
- The cache now stores each family's runs in a keyed blind order (decision (a)). C17 used row positions in one place, matching G4's step records to npz rows, and stopped when the two orders differed. G4 now finds each record by run_id (section 7). A blind-order fixture gives the same rows as the default one (section 15). Section 2 states that C17 uses no row position, and section 3 that no alarm channel is an oracle channel.
- Section 0 holds the 2026-12-18 must-rules block, and line 3 carries the revision date.

The second fix round of 2026-12-18 closed round 3's three C17 minors and two items of the third integration check. Its choices carry the second DELEGATED 2026-12-18 line in section 14.
- G4 type-checks each index entry and its step record before load.steps reads them. A step record that wasn't a dict used to escape G4 as an AttributeError, so the run stopped before verify/gates_c17.txt was written. The round's verify pass found that a dict record with an out-of-range number or a huge range escaped too, as OverflowError or MemoryError. G4 now counts a record's steps before building them and charges any error to that run.
- G1 reads gates.txt inside its check. A gates.txt that wasn't UTF-8 used to raise out of G1 with no G1 line.
- Section 15's run time and memory, and section 13's for step 7, are now measured through the round's memory-capped wrapper and stated as estimates with their conditions. The old range was narrower than round 3's verify runs.
- G0 (c) applies the one-hash-row rule that all six folders share (section 7). A second row for a code file in another spelling, with a wrong hash, used to be ignored. The round's verify pass found three gaps, now closed. The name match was case-sensitive, so a C17_RUN.PY row with a wrong hash passed, and an escaped dot hid a name. A form feed or U+2028 could split a row in two for the check, so G0 (c) now needs printable ASCII. A repeated row now stops with its line numbers.
- G1 needs the line "Check blind (metadata): PASS", as C15 and C16 do. Round 3 declined this as safe by construction, since a real cache's ALL PASS needs the blind check. The integration check asked for it anyway, for consistency.

## 18. Code hash table

The LF SHA-256 of every .py file in this folder outside tests/ (FRC rule 4). G0 checks each row against the file at run time. These rows are the only hash rows the one-hash-row rule allows for these files (section 7, G0 (c)).

| File | LF SHA-256 |
|---|---|
| `experiments/c17_out_of_family/c17_common.py` | 0ac624395d4548f810b1f6b9b64917c4a46096abe5de2004a35ec8fe7fb8c018 |
| `experiments/c17_out_of_family/c17_run.py` | 5e3e9273e1185942fd6a60f3c05bee35a110679b844748d6d34c74499b68293a |

## 19. Fill at freeze

These are the only edits made at freeze. Line numbers are this draft's.

1. Delete line 3, the draft status line, and the blank line after it.
2. In section 18, replace the placeholder in the hash cell of each of the two rows on lines 454 to 455 with that file's LF SHA-256, as 64 lowercase hex digits. Write neither hash on any other line of this file (G0's one-hash-row rule, section 7). Take the hash on the file as it will be committed in commit 2:
   `PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1 python -X utf8 -B -c "import hashlib;[print(f, hashlib.sha256(open(f,'rb').read().replace(b'\r\n',b'\n')).hexdigest()) for f in ('experiments/c17_out_of_family/c17_common.py','experiments/c17_out_of_family/c17_run.py')]"`
3. Rename PRESPEC_DRAFT.md to PRESPEC.md.
4. Write PRESPEC.sha256 beside it. Line 1 holds PRESPEC.md's LF SHA-256. Line 2 holds the UTC time of the freeze:
   `PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1 python -X utf8 -B -c "import hashlib,datetime;p='experiments/c17_out_of_family/PRESPEC.md';print(hashlib.sha256(open(p,'rb').read().replace(b'\r\n',b'\n')).hexdigest());print(datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'))" > experiments/c17_out_of_family/PRESPEC.sha256`
5. Commit 1 holds PRESPEC.md and PRESPEC.sha256 alone. Commit 2 holds the code: c17_common.py, c17_run.py and tests/test_c17.py.

Nothing else changes. After steps 1 and 2 G0's marker check finds nothing and its table check finds the two files, each with one hash row. A veto by the author is an edit to this draft before step 1, not a freeze edit. That edit must keep the file to printable ASCII, tabs and newlines, or G0 (c) stops. Run the tests (section 13, step 3) after commit 2.

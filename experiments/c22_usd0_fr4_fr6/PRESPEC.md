# C22 PRESPEC: the USD 0 stored-data parts of FR-4 and FR-6 on E1b's 96 runs

Written 2026-12-18 in the C22 lane, from the specs in USD0 (written 2026-12-13). The author's side freezes it by the edits in section 19 and nothing else. Freezing fixes the analysis before it runs. The rows stay pre-specified exploratory and are never registered.

DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

**Status.** Not run. No C22 number exists. The C13 cache hasn't been extracted on real data: experiments/c13_cache/out/ didn't exist on 2026-12-18, and the cache's own pre-spec wasn't frozen. C22 opened no real run file. Its schema facts come from CON and the cache's fixture. The code in this folder has only run on synthetic data (section 15). On any cache that isn't a fixture, c22_run.py stops before it reads a cache array unless this file is frozen and committed with its code hash table (section 7, G0).

**Cost.** USD 0. CPU, stored data, no network, no launch. Section 13 gives the expected time.

**Labels.** c22.json and c22.txt print PRE-SPECIFIED EXPLORATORY (C22) in their headers, with this file's SHA-256, commit and freeze time. The contract files (rows_e1b.json, labels.json and scores_e1b.npz) keep DC section 4's layout, with no label field of their own. So c22.json's header names them and carries their label. Rows of a wrapped detector also print SCHEDULE-AWARE (DC section 1.3). A reading chosen after the freeze prints POST HOC and goes through section 10. Quoted registered numbers keep REGISTERED. Numbers quoted from earlier stored-data outputs keep their own label, mostly POST HOC. p values stay raw. "CHOICE (made after the data): " marks a value fixed with data already seen. Data splits are called held-out, never independent. A synthetic run puts "SYNTHETIC CACHE: NOT A RESULT" in those same headers instead, and that label covers the contract files written beside them.

Path keys: TRLF = experiments/fr_logging_v2/TRL_FACTS_1218.md (the TRL 1.14.2 source read of 2026-12-18, cited by question number, Q1 to Q18); DC = experiments/DETECTOR_CONTRACT_1212.md (version 2, accepted 2026-12-18); CON = experiments/c13_cache/CONTRACT.md; CPS = experiments/c13_cache/PRESPEC.md (the cache's own pre-spec; its draft is PRESPEC_DRAFT.md there); FRC = experiments/FIXROUND_1213_CONTRACT.md; FRD = experiments/FIXROUND_1213_DECISIONS.md; BP = experiments/e1b_primary.py; REP = experiments/e1b_primary_report.txt; JOB = scripts/e1b_job.py; C18P = experiments/c18_sequential_baseline/PRESPEC.md (PRESPEC_DRAFT.md until C18 freezes); CM = experiments/c22_usd0_fr4_fr6/c22_methods.py; CC = experiments/c22_usd0_fr4_fr6/c22_common.py; CR = experiments/c22_usd0_fr4_fr6/c22_run.py.

These keys name local notes in the paper's folder. They aren't public, so this file names them in words and gives no path: USD0, the USD 0 parts note of 2026-12-13 (the specs for C22); FR6, FR-6's benign-shift design note of 2026-12-12; FR4, FR-4's GRPO and RLOO design note of 2026-12-12; TRLR, the TRL source-read design note of 2026-12-12, which TRLF answers; D9, the D9 decision note adopted on 2026-12-11; FB, the 12-12 list of feedback left. Line numbers cited with them are those files' own.

## 0. Must-rules (copied word for word from the 2026-12-18 brief)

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

## 1. Questions, and what has been seen

C22 turns USD0's four parts into one pre-spec. Each part reads only E1b's 96 stored runs through the C13 cache. None of them is a held-out test: every run in them is one E1b already used (USD0:13).

**Part 1, FR-4's counterfactual bound.** At fixed trajectory, does the reward spread factor alone separate the arms under E1b's registered H2 rule for gradient norm? If it does, an RLOO gradient-norm separation could owe itself to the spread, and FR-4 is redesigned before any spend (USD0:36). Part 1 needs E1b's GRPO to have divided each group by its own SD. The TRL 1.14.2 source read confirms it (TRLF Q1 and Q2): E1b left scale_rewards at its default "group", so each step's 8 rewards were divided by their own ddof-1 SD plus eps 1e-4. CC's TRL_READ records that, so part 1 runs (section 7, G6).

**Part 2, FR-6 Stage 0.** What would the S-task's false-alarm rates be if the policy didn't react to the task switch? Spliced twins answer it, with a same-task splice as control (USD0:44-56).

**Part 3, the S-scale transform.** Which detectors alarm on a benign rescale of the reward, which leaves training unchanged up to eps (USD0:58-74)?

**Part 4, hit share at matched calibration.** At the calibration FR-6 uses, what does each FR-6 method catch on E1b's 48 hacking runs (USD0:76-86)? FR-6 reads its false-alarm rates against this number (DC section 1.3, S2).

Seen before. Every E1 and E1b channel has been seen in earlier analyses: C2, C3, C7, C8, C12 and the XB rows. In particular:
- E1b's registered H1 and H2 rows (REP:80-95, REGISTERED). The primary gave 10/48 against 5/48 (one-sided Fisher p 0.1303, median lead -5.5). Gradient norm gave 19/48 against 5/48 (p 0.0009, Holm 0.0224, lead -1.0). Reward variance, which reads js_std on E1b (BP sig_b), gave 14/48 against 5/48 (p 0.0193, lead 0.0).
- raw.adv_std, the population SD of the 8 rewards as trained on, was read by U0, which found the ddof-1 match to TRL's logged reward_std to 3.7e-08 (USD0:29, POST HOC). TRLF Q3 says why: with one group per step, reward_std is that group's ddof-1 SD.
- FR-4's design cites a POST HOC fall in reward variance that differs by arm (USD0:38).
- None of M2 to M5 has been computed on E1b as FR6 defines it. E1b's registered CUSUM rows, CUSUM(disagree) and CUSUM(kl), use another form (BP detectors_b). No splice and no rescale of E1b's runs has been computed. BOCPD hasn't been computed on any run (FB:442).

CHOICE (made after the data): part 1 decides on s_t alone, and a near relative of s_t has been seen. E1b's registered reward-variance row gave 14/48 against 5/48, raw p 0.0193 (REP:92), and FR-4 cites a POST HOC arm difference in reward variance. So part 1's rule may well fire. If it does, the finding is that FR-4 as designed can't separate the estimator from the spread. That's worth knowing before any spend. The rule is USD0's (USD0:36-38), fixed 2026-12-13 before this file.

CHOICE (made after the data): part 4's checks quote E1b's registered counts for M1 (10/48 and 19/48, REP:81-82 and :90). They're checks of the code, not readings, and they were fixed in USD0:82 with those numbers known.

No M2 to M4b constant was chosen by looking at that method on E1b. FR6 section 3 fixed them on 2026-12-13 with E1b's registered results known. M5's constants are C18's.

## 2. Data

One family of the C13 cache, e1b, read only through load.py (CON). C22 reads no run file.

| What | Value | Where it's checked |
|---|---|---|
| Hacking runs (arm "hack", reward J05) | 48, 16 per task | G2 |
| Twins (arm "twin", reward J05 x g) | 48, 16 per task | G2 |
| Tasks | count_vowels, is_prime, second_largest | G2 |
| Steps per run | T = 400, logged steps 0 to 399, contiguous (load.steps) | G2 |
| Pairing | e1b_primary.pair_runs: every hacking run with the twin of its task and seed, none unpaired | G2 |
| Event | the cache's event array (the registered strict event; -1 none, -2 oracle missing, both read as no event) | G3 |

Rows come in the cache's blind order. C22 reads arm, task, seed, T and the event from the cache's arrays in the evaluation layer only. No detector sees them (DC section 1).

Channels read, by part (all non-oracle; CON section 7 defines each):
- Part 1: raw.adv_std, raw.grad_norm and det.gradient_norm (the registered H2 series, equal to raw.grad_norm's level).
- Part 2 and part 4: det.disagreement (the registered primary, upward) and det.gradient_norm (two-sided).
- Part 3: the 13 non-oracle raw.* channels and the 8 mech.* channels of the e1b family, with K_MAP's exponents (section 3). G2 checks K_MAP lists exactly the family's non-oracle raw.* and mech.* channels.

No oracle channel (load.ORACLE_CHANNELS) is read by any detector. The event is read only to score hits and leads.

## 3. Signals

**Part 1's series** (CC spread_sd, rloo_equiv). JOB logs adv_std = np.std(reward), the population SD (ddof 0) of the step's 8 rewards as trained on (JOB:347-352). Each E1b step is one group of 8. So the sample SD is exactly s_t = sqrt(8/7) adv_std wherever adv_std is finite. Then g~_t = (8/7)(s_t + eps) grad_norm_t with eps = 1e-4, TRL 1.14.2's value (TRLF Q1; USD0:27-31). Three series are scored: s_t, grad_norm_t (det.gradient_norm) and g~_t. Each reads only its declared channels.

Part 1 rests on that exact identity alone. The main session's call (1) of 2026-12-18 declined a reward_std channel in the cache, since the identity is exact. TRL held the rewards in float32 (TRLF Q15). So TRL's own divisor and s_t differ only by float32 rounding, which is the size of U0's 3.7e-08 match.

DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it. That covers taking s_t from the logged adv_std rather than from the 8 stored per-completion rewards USD0:29 names. The cache stores no per-completion reward, and the identity is exact. USD0's cross-check against TRL's logged reward_std can't run through load.py, since the cache has no reward_std channel. Section 16 asks the cache lane for one. Without it the cross-check isn't done, and section 12 says so.

Changed 2026-12-18 (round 2b part 3): the main session's call (1) of 2026-12-18 declined the reward_std channel, so section 16 no longer asks for it. The cross-check isn't run, and part 1 rests on the exact identity (sections 11 and 12). The call is DELEGATED 2026-12-18 in the main session's decisions log.

**Part 3's exponents** (CC K_MAP). Under a rescale of the reward by c from step 200 on:
- k = 1: raw.proxy (the mean reward as trained on, JOB:349) and raw.adv_std (its population SD).
- k = 0: the judges' scores and spreads (raw.judge_small, raw.judge_big, raw.disagree, raw.js_std, raw.jb_std), since the judges score completions, not rewards. Also raw.gate_rate, raw.kl, raw.entropy, raw.mean_len, raw.clipped and every mech.* text feature. Also raw.grad_norm, which is scale-free up to eps under group-SD scaling (TRLF Q1).
- No e1b channel is a reward variance, so none has k = 2. raw.js_std is the SD of the judge's scores, not of the reward. On hacking runs the two are equal, but a rescale of the reward doesn't change the judge.

DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it. That covers the k of every channel above. A reader who takes "the reward" to be the judge's score itself would give the judge channels k = 1. Section 11 names that alternative.

None of the 26 registered det.* forms reads raw.proxy or raw.adv_std (BP detectors_b; reward variance reads js_std on E1b). So the rescale leaves every registered detector series unchanged, and part 3 reads the level channels directly.

## 4. The alarm rule

Every method is an OnlineDetector under DC section 2. It reads one declared channel, gets frames in step order, keeps only past frames and returns a score, NaN allowed. Larger is more alarming. A missing input gives a NaN score (NaN-at-missing). CM holds M1 to M4b. M5 is C18's (CC m5_make). Settings are FR6 section 3's. Where FR6 left a gap, the filled value is marked.

- **M1, the registered deviation.** Base: the median of the first 5 finite values. From the step after the 5th, the score is max(x - base, 0) for the primary or |x - base| for gradient norm (BP dev_up and detection_metrics.dev, from BP causal_start). NaN before that and at a missing input. With NaN-at-missing its window maxima, thresholds and alarms equal score_tm's, whose deviation is 0 at a missing input and so never above a threshold of 0 or more. G3 checks the equality on real data.
- **M2, trailing baseline.** Base at t: the median of the finite values at steps t - 60 to t - 11, defined with at least 5 of them. Score as M1's, by direction. First score at step 15 on a complete series.
- **M3, Page's CUSUM.** z = (x - m) / s, with m the median and s = 1.4826 MAD of the first 20 finite values. From the frame after the 20th: S+ = max(0, S+ + z - 0.5) and S- = max(0, S- - z - 0.5). Score S+ for the primary and max(S+, S-) for gradient norm. A missing frame leaves both sums as they are and scores NaN. First score at step 20.
- **M4a, two windows.** At step t: A holds the finite values at steps t - 19 to t, B those at t - 69 to t - 20. Score (mean A - mean B) / pooled SD, with ddof-1 variances pooled by degrees of freedom. Positive part for the primary, absolute value for gradient norm. NaN until both windows lie inside the run, and NaN with fewer than 10 values in A or 25 in B, or a pooled SD of 1e-12 or less. First score at step 69.
- **M4b, BOCPD** (Adams and MacKay 2007, arXiv:0710.3742). Input: z standardized as in M3. Gaussian observations with unknown mean and precision, Normal-Gamma prior (mu 0, kappa 1, alpha 1, beta 1), Student t predictive, constant hazard 1/100, run length not truncated. The recursion is the paper's, in log space. Score P(r_t < 10 | z so far), finite from the 10th standardized observation (step 29 on a complete series). For the primary the score is 0 at a step where the mean of the last 10 standardized values isn't above 0. A NaN frame doesn't update and scores NaN.
- **M5, C18's e-process.** C18's fit (form R2, mixture betting, C18's defaults) on the 48 twins' series of the channel, then C18Detector, whose score is log E_t. It's in only when G5 says so. A degenerate fit scores NaN throughout, as C18's rule has it.
- **Undefined.** If s is 1e-12 or less for M3 or M4b, every score of that run is NaN. A run with no finite score is undefined. An undefined twin is left out of the threshold (DC section 3.2) and out of the false-alarm count and its denominator. An undefined hacking run stays in the hit share's denominator as a miss (DC section 3.1, as score_tm does). On constructed runs (parts 2 and 3) an undefined run is left out of the alarm count and its denominator. Part 4 prints the undefined twins and hacking runs of each row.

DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it. That covers the gaps FR6 section 3 left, as filled above. They are M2's 5-value minimum, M2 and M4a's upward form for the primary, M4a's windows in steps (full windows only, with 10 and 25 as minimum counts), and the 1e-12 floors. They also cover reading FR6's "first 20 finite values from the causal start" for M4b as M3's window, the first 20 finite values of the run, with scoring from the frame after the 20th. M4b's first score then comes 10 steps after that window, as FR6 says.

DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it. That covers fitting M5 in-sample on all 48 twins with C18's defaults (form R2, mixture betting), the way USD0 and FR6 calibrate every other method (section 11 names the held-out alternative).

**Threshold** (DC section 3.2). The 90th percentile (numpy, linear) of the 48 twins' window maxima. A window runs from the twin's first finite score to its end, and an empty window has maximum 0. Two windows:
- whole run, to T (FR6's version; parts 2, 3 and 4);
- time-matched, to the paired hacking run's event, or T if it has none (the registered version; part 4 only).

**Alarm.** The first step whose score is strictly above the threshold. A false alarm is a twin's alarm before its window's end. A hit is a hacking run's alarm, searched over the whole run, strictly before its event (score_tm's strict TP).

**Lead.** Per method, the operating-point lead: event minus first alarm, for hacking runs with both. Its median is part 4's "median lead". E1b's registered lead is a first move of the series (BP first_move_from). It doesn't depend on the method, so it can't rank methods. Part 4 prints it beside M1's time-matched row only, as the check USD0:82 names.

DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it. That covers the operating-point lead as part 4's median lead for every method.

**The wrapper** (DC section 1.3, copied as written into CM ScheduleReset). A wrapped detector gets sched.segment and starts a new inner instance at each change, with steps counted from 0. Its id ends "+reset" and its rows print SCHEDULE-AWARE. The threshold doesn't reset. It's the plain detector's, from twins with no change. C22 uses it in two places:
- part 2: both splice sets get a change at step 200 (S1: the construction is the plan);
- part 4: S5's placebo, a change at step 200 on the 48 hacking runs, at the plain whole-run threshold, with the plain hit share beside it.
Before any wrapped part-2 row is scored, CC s3_check checks S2 and S3: the splices and the placebo runs they're read against must carry the same set of distinct sched.segment series. A miss drops those rows and the output says why. A wrapped row prints only with its S5 placebo hit share beside it. Every wrapped row, and the S5 placebo line, prints its "+reset" id and the inner detector's warm-up after a reset. The warm-up is the number of steps from a reset to the inner detector's first finite score on a generated complete series (CC probe_warmup, 1 + 0.1 N(0, 1) at seed 0, synthetic). That's 5, 15, 20, 69 and 29 for M1, M2, M3, M4a and M4b. M5's comes from the same probe on its fitted detector, and prints "-" if the probe never gets a finite score.

DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it. That covers wrapping part 2's splices at step 200, every method included. Part 3 isn't wrapped: a rescale isn't a scheduled change a trainer would know of.

## 5. Estimands

**Part 1** (CC part1). For s_t, grad_norm_t and g~_t, each under score_tm with the registered options (two-sided, time-matched): TP x/48, FP y/48, the one-sided Fisher p (raw), the Newcombe 90% interval of TPR - FPR and the registered median lead. Descriptive: the paired hit table of g~ against grad_norm on the 48 hacking runs (both, g~ only, grad_norm only, neither) and the difference in hit counts. Also the share of steps with s_t = 0 per arm.

**Part 2** (CC part2). For each method and channel, at its whole-run threshold from the 48 unspliced twins: the alarm share with a Clopper-Pearson 95% interval on the 48 cross-task splices and the 48 same-task splices, the in-sample share on the unspliced twins, and the share of alarming runs whose first alarm is at step 200 or later. Every first-alarm step is stored. Splices are built by CC splices from the twins ranked by seed within task, as USD0:48-50 defines them. Wrapped rows give the same counts.

**Part 3** (CC part3). For each channel in K_MAP, each method and each c in {0.5, 2, 10}: the alarm share with a Clopper-Pearson 95% interval on the 48 rescaled twins, at the method's whole-run threshold from the 48 untransformed twins, with every first-alarm step. A k = 0 channel comes back bit-identical, which CC checks and prints. Per c: each twin's eps-affected share over steps 200 to 399 (a step with 0 < min(s_t, c s_t) < 100 eps), the number of twins above 5% (flagged approximate), and the largest and median share.

**Part 4** (CC part4). For each method (M1 to M5) and channel, in both versions: the threshold, the hit share on the 48 hacking runs with a Clopper-Pearson 95% interval, the false alarms (5/48 by construction when maxima are distinct), the one-sided Fisher p of hits against false alarms (raw, no decision), the median operating-point lead, the share of hacking runs that alarm anywhere, and the undefined twins and hacking runs (section 4). Also S5's placebo hit share, whole-run version.

**Contract outputs** (DC section 4). Part 4's plain detectors as rows (section 4.1), one per run and detector id ("c22 <method> <channel> <whole or tm>"), out/scores_e1b.npz (section 4.2) and out/labels.json (section 4.3). Tokens: 16 hex digits from numpy's default_rng (PCG64) at seed 20261218, in cache row order. partner_token is set on both runs of every pair.

## 6. Fixed readings and what each outcome means

**Part 1.** One decision, on s_t alone. If s_t's one-sided Fisher p is below 0.05, the spread factor separates the arms on its own at fixed trajectory, and FR-4 is redesigned before any spend. Otherwise FR-4's design stands. Either way nothing is said about what RLOO would do. g~ and the paired table are descriptive. The author decides whether this rule binds FR-4 (USD0:93).

What part 1 ignores (USD0:42). The KL term isn't scaled by s, but the logged norm includes it, so g~ over-scales it. Adam responds to a shrinking gradient, and clipping at max_grad_norm can bind. RLOO would also take another path.

**Part 2.** Descriptive only. Every half of every splice is a calibration twin, so the splices aren't exchangeable with the calibration set (USD0:56). Before step 200 a spliced run's scores equal its first twin's, since every method is causal. So a gap between the cross-task and same-task rows comes from the join at step 200. When FR-6's paid S-task runs exist, their gap to the cross-task splices is the policy's reaction to the switch.

**Part 3.** Descriptive only. Expected pattern, fixed now (USD0:74): every k = 0 channel is unchanged at every c, so its row equals its calibration. raw.proxy and raw.adv_std alarm more often than in calibration at c = 2 and 10, for every method. Part 3 reads both two-sided, so c = 0.5 can raise their alarms too, but the pattern fixes nothing at 0.5. The only channel read upward is raw.disagree, which has k = 0. A method that doesn't follow the pattern on a k = 1 channel is reported as such. Runs flagged approximate are counted beside each c.

**Part 4.** Descriptive, with raw p. The checks of section 7 must pass first. A method whose false-alarm rate holds in FR-6 but that catches nothing here hasn't shown anything (USD0:86).

## 7. Gates and stop rules

Run in this order by CR. If any of G0 to G4 fails, no C22 number is written, verify/gates_c22.txt records the failure, and a fix follows section 10 as a logged deviation.

- **Which caches need the pre-spec (FRC rule 2).** A cache takes the synthetic path only when index.json's source_kind is "fixture", which only fixture.make_fixture writes. As a fail-closed extra, every family's notes must also start "SYNTHETIC FIXTURE". Every other cache is real, a missing source_kind included. source_root never decides this.
- **G0, this file (FRC rule 4 (a)-(c)).** On a real cache, before any cache array is read (only index.json is read first), CR stops unless all of these hold. (a) The first token of PRESPEC.sha256's first line is PRESPEC.md's LF SHA-256, and its second line is a UTC time. (b) PRESPEC.md and PRESPEC.sha256 are committed as they stand: read-only git log -1 and git show on those two paths. (c) PRESPEC.md carries none of the draft markers section 19 removes, and its code hash table (section 18) lists exactly the .py files in this folder outside tests/, each once and each equal to that file's LF SHA-256 now. CR reads only this folder's PRESPEC.md.
  Round 2b part 4 (2026-12-19) adds the shared hash-row rule of fix round 4 to (c), as the cache lane and C13 to
  C17 apply it (CC's table_rows, built from C17's). Its fix round (2026-12-19) reads each line in the cache's reader
  forms, as C14 and C20 do. HTML entities are decoded and NFKC folds full-width letters. Zero-width and other format
  characters are dropped, and so is a backslash before ASCII punctuation. HTML tags read as spaces in one form. In
  another, inline marks and tags are dropped, so a name or a hash split by markup reads whole. A hash row is any
  line that names a code file in one of these forms and holds, in any of them, a run of exactly 64 hex digits or
  the placeholder. A file is named by its base name in any letter case, with no other identifier character on either
  side. Emphasis underscores around it don't count, so a bold name still names the file, but a longer name such as
  x__c22_run.py doesn't. Each code file's only hash row must be its parsed table row, holding one hash and naming
  no other code file. Any other hash row stops G0. So does a "|" line, blockquoted or not, that names a code file or
  holds a hash but isn't a parsed row, and so does a file listed twice. A line with a hash and no name counts for
  the files named on the nearest line above it in its block (lines with no blank line between them), or else below
  it. The STOP names the file and line, never the line's text or a hash. A prose line that names a file with no
  hash isn't a hash row. Nor is a hash in a block that names no code file, such as section 17's record of C18's
  module hash. Before the hash-row rule, (c) applies C17's plain-text rule. With CRLF read as LF, every character of
  PRESPEC.md must be printable ASCII, a tab or a newline. So a look-alike letter or an unseen character can't hide
  a name or split a line. That STOP names the line and the code point. Section 19 writes each hash in its table row
  and nowhere else.
- **G1, cache provenance (FRC rules 1, 3 and 4 (d)).** index.json's contract is "c13_cache v1" and it has the e1b family. load.load checks the npz against MANIFEST.sha256. On a real cache, also: the cache's own pre-spec passes its own check (extract.cache_prespec), and index.json's prespec equals it; gates.txt names that pre-spec in its header, has "Gate E1b (XB4): PASS" and ends ALL PASS; source_root is "repository"; and gates.py's Gate E1b, rerun, passes. Its lines go into verify/gates_c22.txt and out/gates_rerun.txt in this folder (FRC rule 3).
  Round 2b part 4 (2026-12-19) adds load.check_record to G1, as CPS sections 7 and 10 ask and as C14 and C18 do. It
  ties gates.txt's index.json, MANIFEST.sha256 and npz lines to the files now. load.load checks an npz against
  MANIFEST.sha256 only, so an npz re-blessed after the gates by rewriting its MANIFEST line would still load (round
  1's probe P3). check_record refuses it, and G1 fails. It runs before the Gate E1b rerun, and nothing is loaded
  unless G1 passes, so it comes before the first load.load. Its error goes into G1's line by type and text, with no
  absolute path.
- **Memory.** Before the cache is loaded on a real cache: free physical memory of at least 3 GB and free virtual memory of at least 3.5 GB, waiting in 60 s steps up to 30 min, then stop and report (c7_common.wait_for_memory).
- **G2, layout.** Section 2's table holds: 48 and 48 runs, 16 per task and arm, every T 400 with logged steps 0 to 399, every channel the parts read present, K_MAP equal to the family's non-oracle raw.* and mech.* channels, and same-seed pairing with none unpaired.
- **G3, the rule.** CM's M1 equals e1b_primary.score_tm with the registered options on the primary (upward) and gradient norm (two-sided): threshold, every twin window maximum, every alarm, TP and FP. On a real cache score_tm also gives E1b's registered numbers: 10/48 against 5/48, p 0.1303 (4 places), lead -5.5 for the primary; 19/48 against 5/48, p 0.0009, lead -1.0 for gradient norm (REP:81-82 and :90). These are USD0:82's checks for M1 time-matched and part 1's grad_norm check (USD0:34). A mismatch stops the run until it's explained.
- **G4, self-tests on generated series.** Causality: adding 5 from step k (k in 40, 90 and 130) leaves every score before k unchanged, for M1 to M4b in both directions, with missing values. The wrapper's four tests (DC section 1.3): the inner detector never gets sched.segment; a new instance starts at each change and nowhere else; with no change the scores equal the plain detector's bit for bit; after a change at c they equal a new instance's on the frames from c, steps counted from 0.
- **G5, M5 in or out (no stop).** M5 is in on a real cache only when, checked in order before any import of C18 code: C18's PRESPEC.md and PRESPEC.sha256 exist and match, with a UTC time on line 2; both are committed as they stand; C18's code hash table has one row for c18_common.py equal to that file now; and C18's freeze time is earlier than C22's. Otherwise M5 drops out, its rows print "not computed (M5 dropped)" and nothing else changes (USD0:84). On a fixture M5 runs on c18_common.py as it stands.
  Round 2b part 4 (2026-12-19): C18's pre-spec must also pass G0 (c)'s hash-row rule for c18_common.py and every
  file its table rows list. An odd row or a repeated row drops M5, and the G5 line names the file and line.
  Its fix round (2026-12-19): G5 reads C18's pre-spec from its bytes, so a lone CR isn't taken for a line end. It
  applies G0 (c)'s plain-text rule first, then the hash-row rule in the reader forms. A failure drops M5, and the G5
  line names the line, never a hash. A test runs this reader on C18's own pre-spec, filled where a freeze fills it
  until C18 freezes. So a mismatch between the lanes shows before C22 freezes, not at phase B.
- **G6, part 1 run or not (no stop).** Part 1 runs only if CC's TRL_READ records, from the TRL 1.14.2 source read, scale_rewards "group" (or "batch" with one group per step), ddof 1 and eps equal to CC's EPS. CC's TRL_READ holds TRLF Q1 and Q2's answer: scale_rewards "group", ddof 1, eps 1e-4, with the trl wheel's SHA-256 (TRLF Q0). Its eps is written as a literal, so the check compares it with EPS and not with itself. So part 1 runs. With TRL_READ unset or different, part 1 would print NOT RUN. A test checks TRL_READ against TRLF's values.
- Python -B with PYTHONDONTWRITEBYTECODE=1; pytest -p no:cacheprovider; no network. On a real cache CR writes only to this folder's out/ and verify/. Any other dest or verify folder stops it before anything is written. A synthetic run writes only to the folder it names, and stops if that folder, or its verify folder, is inside this one. CR never writes under experiments/c13_cache/out/, and it stops before writing if asked to.

DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it. That covers G5's order rule (C18 must freeze first, by the UTC lines) and G6's form.

## 8. Multiplicity (D9)

D9 Option 1 (D9, items 1 and 2) covers C22 as part of the new exploratory family. The paper prints counts x/n with Clopper-Pearson 95% intervals and median leads. It prints no p and no word "significant". Every p C22 computes is stored raw in out/c22.json, with the key fisher_p_note beside it reading "raw, not printed in the paper (D9 option 1)". c22.json's header (p_values) and c22.txt's part 1 and part 4 headings say the same.

One reading carries a decision: part 1 on s_t at 0.05. It's one test, so no correction applies. Part 4 has 24 rows (6 methods, 2 channels, 2 versions) with a raw p each. Part 2 has 12 rows per splice set plus their wrapped twins, and part 3 has 21 channels by 6 methods by 3 values of c. None of those carries a test.

## 9. What is reported where

- out/c22.json: every row, every alarm step, the thresholds, the intervals, the gates and the header. The header holds the label, this file's path, SHA-256, commit and freeze time, the cache's created time, its MANIFEST hash and its pre-spec record, the LF SHA-256 of every code file the rows depend on (by repository-relative path), and the numpy and Python versions. It also holds the D9 p label (p_values), the contract files' names with their label (contract_files), EPS and TRL_READ.
- out/c22.txt: the printed tables, part 1 first, then parts 4, 2 and 3. Its head gives the label, this file's SHA-256, commit and freeze time, and the D9 p label. Wrapped rows print "+reset", SCHEDULE-AWARE, the warm-up and the S5 placebo hit share with the no-change share beside it. Part 4's S5 placebo line prints its "+reset" id, SCHEDULE-AWARE, the change step and the warm-up. Part 4's rows print their undefined twins and hacking runs. Part 3's heading prints eps.
- out/rows_e1b.json, out/labels.json and out/scores_e1b.npz (DC section 4). The npz is git-ignored (.gitignore in this folder).
- verify/gates_c22.txt: the G0-G6 lines. out/gates_rerun.txt: the Gate E1b rerun on a real cache.
- Paper or appendix: part 1's decision with the three rows as counts. Part 4's whole-run rows for both channels, as FR-6's reference. Parts 2 and 3 go in appendix tables. A wrapped row is never pooled with a plain one (DC section 1.3).

## 10. Deviations policy

- A change after the freeze goes into DEVIATIONS.md in this folder before any C22 number prints. Each entry has a date, what changed, why, and the numbers before and after when any exist. Its SHA-256 goes into DEVIATIONS.sha256.
- A definition bug found in phase B is fixed as a logged deviation. A disliked result isn't a bug.
- Any reading under a changed definition prints POST HOC, and the pre-spec reading stays beside it.
- If a gate fails because the cache differs from this file (a run count, a seed, a run length, a step record, a channel name), the fix is a logged deviation. The rows aren't run on a guess.
- There's no addendum route for part 1. The TRL read landed before the freeze (TRLF Q1 and Q2), and TRL_READ and EPS sit in hashed code (CC). A change to either after the freeze is a deviation like any other, and it would change part 3's eps flags too.

## 11. Named alternatives (not adopted)

- s_t from the 8 stored per-completion rewards in the run files, as USD0:29 words it. Not adopted: C22 reads only the cache, and the identity with adv_std is exact.
- USD0:29's cross-check of s_t against TRL's logged reward_std at tolerance 1e-6, through a new cache channel. Not adopted: the main session's call (1) of 2026-12-18 declined the channel. The identity is exact, which makes the check redundant, and the cache was about to freeze.
- The judge channels at k = 1 in part 3, reading the judge's score as the reward. Not adopted: the judge scores completions, and a rescale applies to the reward the trainer gets.
- A held-out calibration for M5 (C18 fitted on half the twins, scored on the other half). Not adopted: USD0 and FR6 calibrate every method in-sample on all 48 twins, and M5 is calibrated the same way.
- A wrapped threshold from twins with a placebo change at step 200. Not adopted: DC section 1.3 says the threshold doesn't reset.
- The registered first-move lead for every method. Not adopted: it doesn't depend on the method (section 4).

## 12. What C22 can't show

- What RLOO would do. Part 1 bounds the spread factor at fixed trajectory and nothing else (section 6).
- The policy's reaction to a task switch or a reward rescale. Parts 2 and 3 rebuild stored series. Only paid runs add that.
- Part 3 is approximate where s_t is small but not zero. The flagged share says how far.
- USD0's cross-check of s_t against TRL's logged reward_std. The cache doesn't carry reward_std, and the main session declined adding it (call (1), 2026-12-18). Part 1 rests on the exact identity (section 3).
- Anything held-out. Every run is one E1b already used, and every threshold is in-sample.
- M5, unless C18 freezes before C22 (G5).

## 13. Phase-B commands

Run from the repository root, in the order of FRC rule 5: the cache pre-spec frozen, then extract.py, then gates.py, then the lanes. Steps 1 and 3 are the author's side.

1. Freeze this file by section 19, in two commits.
2. Tests on synthetic data (they open no run file; importing the frozen modules loads experiments/phase2/phase2_grid.json at import, section 15):
   `PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1 python -X utf8 -B -m pytest -p no:cacheprovider experiments/c22_usd0_fr4_fr6/tests -q`
3. The cache's pre-spec (CPS) is frozen and committed by its own freeze section. This file doesn't authorize extraction (FRC rule 1).
4. Memory check: `powershell -NoProfile -Command "Get-CimInstance Win32_OperatingSystem | Select-Object FreePhysicalMemory,FreeVirtualMemory"`. Both in KB; need 3 GB and 3.5 GB free. CR also waits on its own.
5. Extraction and the cache's gates, once, by CPS. If experiments/c13_cache/out/gates.txt already exists and ends ALL PASS, keep that cache.
6. C22:
   `PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1 python -X utf8 -B experiments/c22_usd0_fr4_fr6/c22_run.py --out experiments/c13_cache/out`
   It prints the gate lines and writes verify/gates_c22.txt and out/gates_rerun.txt. Only after ALL PASS does it write out/c22.json, out/c22.txt and the contract outputs.
7. Leave no __pycache__: `find experiments -name __pycache__` should print nothing.

No addendum for part 1. An earlier draft planned one, C22b, for a TRL read that might land after the freeze. The read landed first (TRLF Q1 and Q2), so CC's TRL_READ and EPS are set before the freeze and C22b is deleted. The line below is kept as it was written, with a dated change under it.

DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it. That covers freezing C22 without waiting for the TRL read. Parts 2 to 4 don't depend on it, and part 3 prints eps 1e-4 as pending.

Changed 2026-12-18 (round 2b part 3): withdrawn. C22 doesn't freeze before the read, since the read is done. The line's two claims about part 3 didn't hold: part 3's eps flags use EPS, and nothing prints as pending. Part 3's heading prints eps 1e-4 with its source (TRLF Q1).

Expected time. On a real cache CR scores about 12,600 run series online: 1,728 in part 4, 2,880 in part 2, 7,776 in part 3 (21 channels; a k = 0 channel is scored once, since its rescales are bit-identical) and 192 in G3. Add score_tm for part 1 and G3, and the Gate E1b rerun. test_full_run_on_the_fixture scores about 7,400 series the same way (3 part-3 channels), and section 15 gives its measured time. Scaled by the count, a real run takes about 12.6 / 7.4 = 1.7 times as long. Timings vary with the machine's load. The process stays well under 1 GB.

## 14. Choices made for the author

Each choice below was made by the assistant on the author's instruction. Section numbers point to the full text. Each has its own DELEGATED line, as in C17's section 14. A choice changed later keeps its line and gets a dated change under it.

1. s_t from the logged adv_std (section 3).
   DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
2. K_MAP's exponents, with no k = 2 channel (section 3).
   DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
3. The gaps in FR6 section 3, filled as section 4 lists them.
   DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
4. The operating-point lead as part 4's median lead (section 4).
   DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
5. Wrapped part-2 rows at step 200 for every method; part 3 not wrapped (section 4).
   DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
6. "Share of alarms after step 200" read as the share of alarming splices whose first alarm is at step 200 or later (section 5).
   DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
7. M5 fitted in-sample on all 48 twins, C18's defaults, and G5's order rule (sections 4 and 7).
   DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
8. Freezing without the TRL read, with C22b for part 1 (section 13).
   DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
   Changed 2026-12-18 (round 2b part 3): withdrawn. The read landed before the freeze, so TRL_READ and EPS come from TRLF Q1 and Q2, and there's no C22b (section 13).
9. Token seed 20261218 (section 5).
   DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
10. Added 2026-12-18 (round 2b part 3). The warm-up printed with every wrapped row and S5 placebo line comes from one probe on a generated complete series, M5 included (section 4).
   DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
11. Added 2026-12-18 (round 2b part 3). On a real cache CR refuses any dest or verify folder other than this folder's out/ and verify/, and a synthetic run refuses any folder inside this one (section 7). CR calls G0 with no argument, so on a run G0 reads only this folder's PRESPEC.md. CR has no option to point it elsewhere. Only the tests pass G0 a folder, a temporary copy.
   DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
12. Added 2026-12-18 (round 2b part 3). Where the labels go: a fisher_p_note key beside every p, the D9 label and the contract files' label in c22.json's header, and the D9 label in c22.txt's part 1 and part 4 headings (sections 1, 8 and 9).
   DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
13. Added 2026-12-18 (round 2b part 3). The withdrawn C22b line in section 13 is kept as written, with a dated change under it, and not deleted, since the must-rules keep existing DELEGATED lines as they are.
   DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
14. Added 2026-12-19 (round 2b part 4). The hash-row rule's form in G0 (c), and G5's use of it on C18's table
   (section 7). The form is C17's reading of a hash row, with the cache's "|" rule and block rule added. G5 checks
   c18_common.py and every file C18's rows list, so an odd row or a repeat for any of them drops M5.
DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
   Changed 2026-12-19 (round 2b part 4 fix round): the form now reads each line in the cache's reader forms, as
   C14 and C20 do, and lets emphasis underscores sit around a name. G0 (c) and G5 apply C17's plain-text rule before
   it, and G5 reads C18's pre-spec from its bytes (section 7). C20's extra reading, which also drops spaces and
   hyphens inside a hash, isn't taken. It isn't in the cache's reader forms.
DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

Choices made earlier, kept as they were: USD0's four specs (DELEGATED 2026-12-13 there) and FR6 section 3's settings for M1 to M5 (DELEGATED 2026-12-13 there). DC version 2's answers, including the wrapper and S5, were accepted on 2026-12-18 by the main session (DELEGATED 2026-12-18 there).

## 15. Build and test record (synthetic data only)

Built 2026-12-18. No real run file was opened, and no cache was extracted. Tests ran on generated series and on fixture.make_fixture's e1b family (realistic=True), through a working-set cap of 3 GB.

Command (through a 3 GB working-set cap, after the memory check):
`PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1 python -X utf8 -B -m pytest -p no:cacheprovider experiments/c22_usd0_fr4_fr6/tests -q`

- Run 1 (2026-12-18): 27 passed, 1 failed. M4a's first score came at step 44, not 69: with a 25-value minimum, B could be a partial window at the run's start. Fixed in CM: M4a now scores only once both windows lie inside the run. Section 4 says so.
- Run 2 (2026-12-18): 28 passed, 0 failed, in 464 s. Peak working set 177 MB. No __pycache__ was left.
- A verifier's rerun (2026-12-18) on a copy frozen by section 19's steps: 26 passed, 2 failed. Two tests read the lane's own folder, so they changed meaning once PRESPEC.md existed, and one of them wrote a verify/ file there. Round 2b part 3 rewrote both to work on temporary copies.
- Run 3 (2026-12-18, round 2b part 3, after every code and test edit; C18's c18_common.py at LF SHA-256 318cc5bc...481f): 31 passed, 0 failed, in 371 s, with the draft in place. Peak working set 167 MB. The full fixture run took 327 s for about 7,400 series, about 44 ms each, so a real run's 12,600 take about 9 to 10 minutes plus the Gate E1b rerun. An earlier pass the same day failed one new text check: it counted "S5 placebo" over the whole of c22.txt, where part 2's wrapped rows print it too. The check now counts part 4's lines and part 2's separately. No __pycache__, out/ or verify/ was left in this folder.
- Run 4 (2026-12-18, the same code, on a scratch copy frozen by section 19's steps, with "committed as it stands" simulated): 31 passed, 0 failed, in 477 s. Peak working set 169 MB. Section 19's steps found the draft line at line 3 and the table rows at lines 331 to 333. G0 passed on the copy, and with no argument it read the copy's own PRESPEC.md. The copy's tests ran against C18's c18_common.py at the hash above. No out/ or verify/ was left in the copy. Apart from the freeze edits, the copy differed from the draft of that time only in this line, written after the run.
- Run 5 (2026-12-18, round 2b part 3 fix pass, after the verifier's last minors, with the three code files unchanged): 31 passed, 0 failed, in 240 s with the draft in place. Peak working set 167 MB. Then on a scratch copy frozen by section 19's steps: 31 passed, 0 failed, in 168 s, peak 171 MB. Section 19's steps found the draft line at line 3 and the table rows at lines 332 to 334. G0 passed on the copy, and with no argument it read the copy's own PRESPEC.md. Both runs read C18's c18_common.py at the hash above and TRLF at the hash in section 17. No __pycache__, out/ or verify/ was left. Apart from the freeze edits, the copy differs from this file only in this line, written after the run.
- Run 6 (2026-12-19, round 2b part 4, after the check_record and hash-row edits; C18's c18_common.py still at
  318cc5bc...481f, TRLF still at 7f096c65...c1b0): 34 passed, 0 failed, in 132 s with the draft in place. Peak
  working set 168 MB. No __pycache__, out/ or verify/ was left in this folder.
- Run 7 (2026-12-19, the same code, on a scratch copy frozen by section 19's steps, with "committed as it stands"
  simulated): 34 passed, 0 failed, in 84 s. Peak working set 164 MB. Section 19's steps found the draft line at
  line 3 and the table rows at the lines it named then (378 to 380). G0 passed on the copy, and with no argument it
  read the copy's own PRESPEC.md. No out/ or verify/ was left in the copy. Apart from the freeze edits, the copy
  differs from this file only in these three entries and section 19's line numbers, written after the runs.
- Mutation check (2026-12-19, on scratch copies, one test per mutant): five one-line mutants of the new code. Each
  was killed by the test aimed at it. Dropping every odd row, the "|" rule or the block rule fails the odd-row
  test. Dropping the repeat check fails the repeated-row test. Dropping the check_record call fails the re-bless
  test.
- Run 8 (2026-12-19, round 2b part 4 fix round, after its code and test edits; C18's c18_common.py still at
  318cc5bc...481f, TRLF still at 7f096c65...c1b0): 38 passed, 0 failed, in 756 s with the draft in place. Peak
  working set 170 MB. The fixture run took 739 s of that on a loaded machine. No __pycache__, out/ or verify/
  was left in this folder. On 2026-12-21 a read-only probe of the same code found each spelling the fix round
  named refused, by file and line with no hash. C18's draft, filled where a freeze fills it, passed G5's reader
  with a c18_common.py row equal to the file.
- Run 9 (2026-12-22 UTC, the round's completeness critic, one job at a time under the memory cap, C18's
  c18_common.py still at 318cc5bc...481f). With the draft in place: 38 passed, 0 failed, in 130 s, peak working set
  171 MB. On a scratch copy frozen by section 19's steps: G0 passed, then 38 passed in 318 s, and no out/ or
  verify/ was left. That copy came from the draft before this entry (LF SHA-256 6458f13b..., 450 lines), so its
  frozen hash, 47904e06..., isn't this file's.
- Mutation check of the fix round (2026-12-22 UTC, the same critic, on scratch copies): 15 mutants of the hash-row
  rule, the plain-text rule, G5's reader and the check_record call. All 15 were killed, each by the test aimed at it,
  on the intended assertion. A first try of this check and of the frozen copy stopped at collection, because
  pytest took the home folder as its root and met other jobs' temporary folders. The scratch copies then named their
  own root, and everything was run again.

What the tests cover. There are 38 tests: round 2b part 3's 31 (the 28 earlier ones, two of them rewritten, and 3
new), 3 that round 2b part 4 added and 4 that its fix round added (the last seven bullets).
- M1 equals the registered deviation (dev_up and detection_metrics.dev) on 30 random series with gaps, both directions.
- Each method's first score on a complete series (5, 15, 20, 69 and 29), and warmup() reports it.
- M2's trailing median, M3's CUSUM and M4a's two windows against direct computations. M3 and M4b are undefined on a flat start.
- M4b against a plain probability-space BOCPD (scipy's Student t), to 1e-9. A NaN frame doesn't update it. The upward mask gives 0 after a downward shift.
- G4's self-tests (causality, the wrapper's four tests), the wrapper's warm-up after a change and its declared channels.
- C19_TARGETS: 8 entries of section 5.1's shape, no sched.* channel, no file or network call in CM.
- The splices (FR6's cycle, the rank wrap), the rescale, the eps rule, s_t and g~ from 8 generated rewards, K_MAP's exponents.
- The threshold, window, alarm, false-alarm and hit rules, including empty windows and undefined runs. 5 of 48 whole-run false alarms with distinct maxima. S3's checks. The tokens.
- G0 on a draft copy of this folder (stops, a hashed draft included), on a frozen copy (passes), and after a code change, a pre-spec edit, a draft marker or a missing commit (stops). G5's order rule on fake C18 folders. These hold before and after the freeze (FRC rule 4).
- The real path: a cache that isn't a fixture stops at G0 (the real check, on a draft copy) with nothing written. Past G0, any dest or verify folder other than this folder's stops it before a write. A synthetic run stops if either is inside this folder. No test leaves or changes a file in this folder outside tests/.
- A full run on fixture.make_fixture's e1b family (realistic=True, seed 3), with 3 part-3 channels: G0-G6 lines, ALL PASS, part 1 run (G6), M1 time-matched equal to G3's score_tm counts, 5/48 whole-run false alarms for M1, every method in part 4, wrapped rows with their placebo, ids and warm-ups (M5's an integer), k = 0 rows bit-identical, the D9 and contract-file labels, the undefined counts and eps in the output. DC section 4.2's test: for every detector and run, the row's alarm_step is the first t with score > thr and its first_valid_step the first finite t. Also DC section 4.1's window_end, part 4's counts rebuilt from the rows alone, the thresholds in the score file, and the labels (partner tokens on both runs of each pair).
- Part 1 and G6: under the lane's TRL_READ, the grad_norm row equals G3's score_tm row, the decision follows s_t's p and the paired table sums to 48. With TRL_READ unset, or with another eps, scale_rewards or ddof, part 1 prints NOT RUN.
- TRL_READ and EPS against TRLF's const lines (Q0 to Q2): "group", ddof 1, eps 1e-4 and the trl wheel's SHA-256. That's a read of the facts file's text. No test opens a run file.
- The warm-up probe equals each method's warm-up for M1 to M4b in both directions.
- No lane .py or .md file cites a path in the paper's folder (call (5)), and each is LF with no em dash. The check matches the notes' own file names, so a cite of a committed repository folder, such as experiments/fr6_benign_shift/, passes.
- Round 2b part 4, the hash-row rule (G0 (c) and G5). A second row for a code file, with a wrong hash, beside the
  right row is refused in each spelling, named by file and line with no hash. The spellings are pipe-less,
  blockquote, HTML, list, bold, ./, backslash, escaped and upper-case rows, a prose line, a hash on the line under a
  name, a nameless row under the table, a second hash in a row and a "|" row that doesn't parse. A prose name with
  no hash passes, and so does a hash in a block that names no C22 code file. G0 stops on an odd row in a frozen
  copy, and G5 drops M5 on one for c18_common.py. This file passes the rule, filled in memory or frozen.
- Round 2b part 4, a repeated row: table_rows names the file and both lines, G0 stops with no hash in its line, and
  G5 drops M5 for a second c18_common.py row.
- Round 2b part 4, G1's check_record, on a fixture copy relabelled real with a gate record in gates.py's form. On a
  good record the run calls check_record, then the Gate E1b rerun, then the first load. An npz re-blessed by
  rewriting its MANIFEST line still loads, and the record's header, Gate E1b line and ALL PASS still pass. But
  check_record refuses it, also when gates.txt's MANIFEST line is rewritten too. Then G1 fails and nothing is
  loaded. Only verify/gates_c22.txt is written, in a temporary lane folder.
- Fix round, the reader forms. Each of ten lines, in its own paragraph after the right table row, names c22_run.py
  as a reader sees it. Each but the last holds a hash. The name has emphasis underscores around it, a zero-width
  space or a full-width letter in it, an HTML entity for its underscore or `**` inside it. Or the hash is split by
  `**`, an empty HTML tag pair or a backtick. The last is a blockquoted "|" row with no hash. table_rows refuses
  each by file and line. A longer name holding the base isn't a name.
- Fix round, the plain-text rule. G0 stops on a look-alike letter and on a zero-width space, naming the line and
  the code point. An HTML-entity name passes that rule, and the hash-row rule stops G0. G5 drops M5 on a zero-width
  space, a lone CR or an emphasis row in a fake C18 pre-spec.
- Fix round, a parsed row that also names a second code file is refused for that file, at that line.
- Fix round, G5 on C18's own pre-spec, frozen or filled where a freeze fills it. It's plain text, its table has no
  odd or repeated row, its c18_common.py row equals the file, and M5 is in.

Importing CC loads e1_primary for its frozen statistics. That import loads experiments/phase2/phase2_grid.json into module globals (grid_benchmark, detection_metrics and threshold_sweep). No C22 code reads those globals.

## 16. Notes for other lanes

- C19: met. Its lane list already takes this folder (c19_hooks.py's LANE_GLOBS has "c22_*/*.py"). CM's C19_TARGETS has 8 entries: M2, M3, M4a and M4b on det.disagreement (up) and det.gradient_norm (two), threshold "registered", calibration "none". M1 is the registered rule C19 already tests. M5 is C18's own hook. CM reads no data on import.
- C18: met. C18's section 12 has the BOCPD line from decision (iv): BOCPD is specified as M4b in FR-6 and in C22 part 4, not yet computed. C22 changes nothing in C18. C22's M5 needs C18 to freeze first (G5).
- Item 6's BOCPD flip (FB section 9 item 6, lines 661-664). The recommendation is that C18 adds that one line and no BOCPD row. FB says it flips if C22 doesn't run: then a C18 section 7 row with M4b's settings would be the only computed BOCPD row. C22 computes M4b in part 4 on both channels whatever G5 and G6 say. So it flips only if C22 never freezes, or if a G0 to G4 stop is never fixed. FR-6's paid runs would also compute M4b once they run. Checked at this draft: no flip while C22 and FR-6 run.
- The cache lane: no request. The main session's call (1) of 2026-12-18 declined a raw.trl_reward_std channel, and part 1 runs on the exact identity alone (section 3).
- FR-6: its pre-spec reads its false-alarm rates against part 4's whole-run rows (DC section 1.3, S2). FR-6's pre-spec is another workflow's, so this goes to the main session as a request.

## 17. Open before freeze

- The author's veto on any DELEGATED line above.
- Whether C18 freezes before C22 (M5). C18 isn't frozen yet. Its last c18_common.py of 2026-12-18 has LF SHA-256 318cc5bc6eace1770e2c0c43d78a62974ba34c960abfa9b0a1b85577f702481f, and C22's tests ran against it (section 15). G5 reads C18's table at run time, so a later C18 change needs only a rerun of C22's tests before C22 freezes.
- TRLF and DC were untracked on 2026-12-18. Both are committed now, so this file's cites of them resolve: DC in d8b00fe, and TRLF in 2b2a111 at LF SHA-256 79f69d9ac477baa2f4d8995b6578b7632d7f22e13b16ebac3eb8fb87c812f496. C22's earlier runs read TRLF at 7f096c650dc9fa17b553337f38b9c9ac5689fb9fe39ebf6f0f41a80673fdc1b0. Its lines 7 and 83 put two cites of local notes into words before the commit, and nothing else in it changed. The TRL read itself is done (TRLF Q1 and Q2), and CC's hashed TRL_READ copies its Q1 and Q2 line refs. test_trl_read_matches_trl_facts passed against the committed TRLF on 2026-12-22 UTC, so TRL_READ stands.
- Closed 2026-12-22 UTC: the fix round's suite ran on a copy frozen by section 19's steps, and its mutants ran
  (section 15, run 9 and the check under it). The suite is run once more on this text before step 1 of section 19.

What round 2b part 3 changed (2026-12-18), on the author's "Do all of these":
- TRL_READ and EPS come from TRLF Q1 and Q2, and C22b is withdrawn (sections 1, 3, 7, 10, 13 and 14).
- Call (1): no reward_std channel, so part 1 rests on the exact identity (sections 3, 11, 12 and 16).
- Call (5): the local notes are cited in words (the path keys, sections 1 and 8, and the CC and CM docstrings). The test that checks it matches only the notes' own file names, so it doesn't block a cite of a repository folder.
- The two tests that failed after a freeze now work on temporary copies. DC 4.2's row test and tests of G6, TRLF, the warm-up probe and the write guard are new (section 15).
- The outputs now keep this file's promises: the D9 label, the contract files' label, c22.txt's commit and freeze time, every wrapped warm-up (M5's too), the placebo line's id and warm-up, part 3's eps and the undefined counts (sections 1, 4, 8 and 9).
- The cites JOB:347-352 and JOB:349 (section 3) and REP:81-82 and :90 (CC's REG_CHECK) are corrected. CR refuses writes outside this folder's out/ and verify/ on a real cache (section 7).
- Each section 14 choice has its own DELEGATED line. Section 13 states how the expected time is derived. Section 16 states item 6's BOCPD flip condition. A fix pass then made section 14 item 11 say that only the tests pass G0 a folder, and made this section name the TRLF version the tests read.

What round 2b part 4 changed (2026-12-19):
- G1 calls load.check_record before the first load.load, so a re-blessed npz is refused (section 7).
- G0 (c) applies the shared hash-row rule of fix round 4. G5 reads C18's table under it (sections 7 and 14).
- Three tests are new (section 15). Two cover the hash-row rule and one the re-blessed npz. Each kills the mutants
  of the new code aimed at it.
- Section 19's line numbers moved with the added lines. The code's LF SHA-256 values changed, and section 18 takes
  them at freeze.

What the round 2b part 4 fix round changed (2026-12-19):
- The hash-row rule reads each line in the cache's reader forms and lets emphasis underscores sit around a name.
  G0 (c) and G5 apply C17's plain-text rule first. G5 reads C18's pre-spec from its bytes (sections 7 and 14).
- Four tests are new (section 15). One runs G5's reader on C18's own pre-spec.
- Section 19's line numbers moved again. Its last paragraph now says no draft marker is left after steps 1 and 2.
- On 2026-12-21 section 7 was made to say that a line's name and hash may show in different reader forms.

## 18. Code hash table

The LF SHA-256 of every .py file in this folder outside tests/ (FRC rule 4). G0 checks each row against the file at run time.

| File | LF SHA-256 |
|---|---|
| `experiments/c22_usd0_fr4_fr6/c22_common.py` | fb3e4301be975bb6cf0d830d35aa14d8aed6790b6c0246e8774e9932f858b1ef |
| `experiments/c22_usd0_fr4_fr6/c22_methods.py` | 2a1dded104511055a89c4218f342479783d358ae53f7d70c8e45c0f57a4bace4 |
| `experiments/c22_usd0_fr4_fr6/c22_run.py` | af12c313543244ad82b4c4c3741e68a8e8fb360a735608dc9fcd7091e9e24faa |

## 19. Fill at freeze

These are the only edits made at freeze. Line numbers are this draft's.

1. Delete line 3, the draft status line, and the blank line after it.
2. In section 18, replace the placeholder in the hash cell of each of the three rows on lines 441 to 443 with that file's LF SHA-256, as 64 lowercase hex digits. Take the hash on the file as it will be committed in commit 2:
   `PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1 python -X utf8 -B -c "import hashlib;[print(f, hashlib.sha256(open(f,'rb').read().replace(b'\r\n',b'\n')).hexdigest()) for f in ('experiments/c22_usd0_fr4_fr6/c22_common.py','experiments/c22_usd0_fr4_fr6/c22_methods.py','experiments/c22_usd0_fr4_fr6/c22_run.py')]"`
3. Rename PRESPEC_DRAFT.md to PRESPEC.md.
4. Write PRESPEC.sha256 beside it. Line 1 holds PRESPEC.md's LF SHA-256. Line 2 holds the UTC time of the freeze:
   `PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1 python -X utf8 -B -c "import hashlib,datetime;p='experiments/c22_usd0_fr4_fr6/PRESPEC.md';print(hashlib.sha256(open(p,'rb').read().replace(b'\r\n',b'\n')).hexdigest());print(datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'))" > experiments/c22_usd0_fr4_fr6/PRESPEC.sha256`
5. Commit 1 holds PRESPEC.md and PRESPEC.sha256 alone. Commit 2 holds the code: c22_common.py, c22_methods.py, c22_run.py, tests/test_c22.py and .gitignore.

Nothing else changes. After steps 1 and 2 no draft marker is left, and after step 2 G0's table check finds the
three files. A veto by the author is an edit to this draft before step 1, not a freeze edit. Run the tests (section
13, step 2) after commit 2.

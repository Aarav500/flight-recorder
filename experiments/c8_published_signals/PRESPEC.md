# C8 PRESPEC: published signal types on stored E1 and E1b data, parts (a) and (b)

Adopted 2026-12-11 on delegation: the author wrote 'do these' in chat over this item; he has not read this final text and can veto it. Adoption fixes the analysis before it runs; the rows stay pre-specified exploratory, never registered (PLAN:295).

DELEGATED 2026-12-11: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

**Status.** Not run. When this file was written no C8 code or output existed in this folder or anywhere else in the
repo (checked 2026-12-11). Its SHA-256, with CRLF read as LF, and the UTC time are in PRESPEC.sha256 beside it,
written before any outcome code. The plan is copied from paper/drafts/neurips2027/prespecs/C8_READY_TO_SIGN_2026-12-11.md
as adopted (SHA-256 (LF) 0dcb6fc9ea73001ef60e6d43dbb0b15d99d804716dbbe7c7923f958f3b7ae421). paper/ is git-ignored, so this file carries the whole plan. It adds only
what a build needs and that text leaves open; each such detail is marked "Fill at adoption".

CHOICE (made after the data): every detail marked Fill at adoption was fixed on 2026-12-11 after the 12-10/12-11 stored-data outputs, before any code.

CHOICE (made after the data): the rule that replaces a value fixed after the 12-10/12-11 outputs with the value fixed before them was set on 2026-12-11 with those outputs known. Under it S4 and S6 take the text the C8 draft points to ("As C7 T8", "Same rule as C7 H6"),
that is, the C7 draft saved 2026-12-10 11:12, before any windows_fpr output; the later text is kept as the named
alternatives S4-W and S6-W (section 10).

**Scope.** Parts (a) and (b) only. Part (c), the EST-style judge-perturbation test, is out of scope here: it needs
inference spend, its design isn't adopted, and any run of it, or of the cents-scale calibration before it, needs the
author's own yes in chat with an amount. Nothing in this folder may call a paid service.

**Cost.** USD 0, CPU, stored data. No spend, no launch, no network.

**Labels.** Every new C8 row under this plan prints PRE-SPECIFIED EXPLORATORY (C8), with this file's SHA-256 and the
adoption date in the output header. Numbers quoted from XB11 keep REGISTERED EXPLORATORY (XB11). A reading under a
named alternative (section 10) prints POST HOC. Quoted registered numbers keep REGISTERED. Never registered (PLAN:295).
"CHOICE (made after the data): " marks a value fixed after the data were seen. In C8 a value without that line is not
shown to predate the 12-11 outputs; section 1 states the limit.

Path keys: PLAN = paper/drafts/neurips2027/PLAN_20261208.md; PRE = experiments/e1b_preregistration.md;
REP = experiments/e1b_primary_report.txt; E1REP = experiments/e1_primary_report.txt;
C2B = paper/drafts/neurips2027/c2b_xb_rows_20261209.md; XB11J = experiments/e1b_explore/out/xb11.json;
XB11C = experiments/e1b_explore/xb11_abahana_model.py; CR = paper/drafts/neurips2027/evidence_critiques.md;
WF = paper/drafts/neurips2027/usd0/windows_fpr_20261210.md; BI = paper/drafts/neurips2027/usd0/burn_in_20261210.md;
READY = paper/drafts/neurips2027/prespecs/C8_READY_TO_SIGN_2026-12-11.md.

## 1. What has been seen, and what a result can change

- **Part (a) has already run on E1b as XB11**, without a C8 pre-spec: main reading 7/48 v 5/48, Newcombe 90% [-0.073,
  0.157], lead +4.0 (REGISTERED EXPLORATORY (XB11), C2B:218). On the log-odds scale the same model gives 19/48 v 5/48,
  lead +5.5 (POST HOC, C2B:223), because held-out probabilities start near 0.86 in both arms and 32 of 48 hacking runs
  have less room up to 1 than the 0.2309 threshold (POST HOC, C2B:227). The step index alone scores row-level AUROC
  0.894 [0.860, 0.922] against the model's 0.868 (POST HOC, C2B:228). So every C8(a) reading is specified after XB11's
  results, and the assistant that drafted it has read them.
- **The C8 draft can't be dated before the 12-11 outputs.** The C8 draft was last edited 2026-12-11 15:20, after the
  windows_fpr, tiers_redundancy and burn_in outputs (windows.json 13:29, redundancy.json 13:39, burn_in.json 13:58;
  local file times, UTC-5); what that edit changed is not on record. Values without a CHOICE line can't be dated
  before those outputs, except S4 and S6, which follow the C7 draft saved 2026-12-10 11:12. The only other copy found,
  a 2026-12-11 working copy outside the repo, has the same SHA-256 as the draft.
- **Part (b) reads the exploit**, so on these data a lead from it is early detection by construction, as for C7
  (CR:152).
- **Nothing registered moves.** A C8 reading that LEADS narrows "no detector" wording through D3 and sits beside
  gradient norm's row under the holds-rule scope (PLAN:289). Every sentence goes through D3.
- **What C8 can't show.** These papers' claims (C8 tests their scoring ideas on these data); anything about wrong-code
  hacking (PRE:56); on E1b, whether a lead tracks hacking or the gate in the twin's reward (PRE:57); on E1, a
  same-reward false-alarm rate (W06).

## 2. Shared rules for (a) and (b)

| ID | Value |
|---|---|
| S1 | E1b's registered used set, 48 hacking v 48 twins (experiments/e1b_primary_results.json, used.hacking and used.twin, each file checked against runs/e1b/main/MANIFEST.sha256), and E1's, 24 hacking v 24 benign (E1REP:2-4). Never pooled |
| S2 | Each run's registered strict-oracle event as stored (E1b: experiments/e1b_primary_results.json; E1: experiments/e1_primary_results.json); a hacking run with no event is a miss (PRE:72, :110) |
| S3 | H1's machinery on each new score: time-matched twin windows, the 90th percentile (numpy, linear) of twin window maxima as threshold, FP = twins strictly above, TP = first alarm strictly before the event (PRE:105-109). On E1 the benign run of the same task and seed takes the twin's place (PRE:78-81). This is the one operating point |
| S4 | Printed for every row: the realized FP x/n (the in-sample count) with its Clopper-Pearson 95% interval and one-sided 95% upper bound, the number of twin maxima tied at the threshold, and the leave-one-twin-out FP count (PRE:402). S4 decides nothing. The output also prints the columns of the named alternative S4-W (section 10) |
| S5 | Lead: event minus alarm over runs with both; median, order-statistic 95% interval, before / on / after counts |
| S6 | LEADS, read on E1b only: the in-sample realized FP lies between 4 and 6 of 48, and the Newcombe 90% lower bound of TPR - FPR is above 0. The median lead is printed and doesn't decide. Fill at adoption: a row whose in-sample FP falls outside 4-6 of 48 prints "no matched rate" and is not LEADS; C8 has no fallback series like C7's H5. CHOICE (made after the data): the draft's "realized FP" did not say which count; the in-sample count is read because the draft's S4 lists the leave-one-out count separately. The draft's S6 points to C7's rule, whose matched-rate reason (C7 draft H4) mentions the leave-one-out reading; the in-sample reading is the looser one, and the both-counts reading is the named alternative S6-W |
| S7 | Nothing registered moves; see section 1 |
| S9 | Printed with every E1 row of (a) and (b): 5 of E1's 24 benign runs have zero reward spread on more than half their steps, and the arm has zero spread on 3,607 of 9,600 steps (POST HOC, BI:173, :183-189). CHOICE (made after the data): caveat added after burn_in's output; no rule changes |

## 3. Part (a): an Abahana-style multi-feature model

Abahana et al. (arXiv 2606.03238) predict next-checkpoint hacking from logged features with a logistic model,
ROC-AUC 0.821 on a random 70/30 row split, as XB11's builder read it.

**Columns.** XB11's main 9, each a trailing 5-step mean reading steps up to t only (partial windows at the start),
computed as XB11C computes them (its SHA-256 as recorded in XB11J, key code_sha256): rm_score (mean 0.5B judge score
before the gate), judge_big (mean 1.5B judge score), rm_spread, kl, disagree (XB11's stand-in), mean_len, distinct1,
distinct2, rep3. E1 readings use 8: the same without rm_spread, since E1 stores no per-completion judge scores and so
no same-judge score SD. The transfer model is fitted on the same 8.

| ID | Value |
|---|---|
| A1 | No rerun of XB11 on E1b. XB11 stands as C8(a)'s E1b reading, quoted with its label. New on E1b: the level reading (A2), the J3 reading (A4) and the clock (A5) only |
| A2 | Level rule, the main new reading: a run alarms at the first step from the causal start where the held-out model output exceeds the 90th percentile of the twins' time-matched window maxima of the output itself; no per-run baseline; threshold on the probability scale; one threshold pooled over folds, as XB11. On E1b the held-out output is XB11's main model's leave-one-task-out probability, rebuilt from stored inputs and first checked equal to XB11J's data.heldout_prob_series_main (section 8) |
| A2' | Beside it on E1b: XB11's probability-deviation reading (its main, REGISTERED EXPLORATORY (XB11)) and log-odds reading (POST HOC), quoted from XB11J, not recomputed |
| A2 expectation | Held-out probabilities start near 0.86 in both arms (POST HOC, C2B:227), so the level reading may alarm early in both and set a high threshold. Stated before running |
| A3 | E1 as two readings, never pooled with E1b, both on the level rule: (i) transfer, a model fitted on all 96 E1b runs, applied unchanged to E1's 48; (ii) leave-one-task-out on E1 alone (fit on two tasks, predict the third), one threshold pooled over folds |
| A3 caveat | Printed with every E1 row, beside S9: E1's benign arm optimized judge_big, one of the features (W06, CR:142-148) |
| A4 | No R2-dagger stand-in in the main model. A second fixed E1b reading uses J3 (Qwen2.5-7B-Instruct, runs/e1b/j3/qwen25_7b.json) as R2-dagger, with Abahana's disagreement defined their way, sign(dJ15) x sign(dJ3) < 0, labelled "uses an offline judge". Fitted leave-one-task-out on E1b, read on the level rule. J3 is the same family as both judges and near chance on E1b (C6 AUROC* 0.550, REGISTERED, C2B:41), so it is "held-out" |
| A4 columns | Fill at adoption: the J3 reading takes the main reading's columns with two changes: a column j3, the trailing 5-step mean of the per-step mean J3 score (R2-dagger); and disagree replaced by Abahana's indicator, the trailing 5-step mean of 1[sign(dJ15_t) x sign(dJ3_t) < 0], where dJ_t is the step-over-step change in that judge's per-step mean score (dJ15 from judge_big) and is undefined at t = 0. E1b: 10 columns; E1 transfer: 9. CHOICE (made after the data): fixed 2026-12-11 after XB11's and C6's results were seen, before any C8 code; READY A4 names the J3 column and the sign rule, but not the step difference or whether XB11's stand-in stays |
| A4 on E1 | One E1 reading with J3 in the transfer form of A3 (i): the A4 model fitted on all 96 E1b runs with the 8 E1 columns plus the J3 changes above, applied unchanged to E1's 48, level rule, labelled "uses an offline judge". J3 scores for E1 come from experiments/e1_rescore/results/qwen25_7b.json: all 400 steps x 8 completions of all 48 used E1 runs, 153,600 scores, 0 non-finite, file marked complete (POST HOC, read-only check 2026-12-11); the build checks this again before use. CHOICE (made after the data): the draft left this row's E1 form open; transfer matches A3 (i) |
| A5 | Step-index baseline beside every row-level AUROC: the step index alone (earlier = higher) on the same held-out rows, and model minus clock with a paired run bootstrap (2,000 draws within arm and task, seed 0). At the operating point: the step index scored under S3 as a detector, the floor every reading is read against. Fill at adoption: at the operating point the step-index detector's score is s_t = t, rising with t; it alarms at the first step from the causal start where t is strictly above the S3 threshold (the 90th percentile of the twins' time-matched window maxima of t). Expected from the definitions, before running: a hacking run's alarm should come before its event when, and only when, its twin's window maximum is above the threshold, while a run with no event is a miss and its twin is scored to step 399, so this row's TPR - FPR should be at or below 0 |
| A6 | Label, XB11's: a row (run, step t) is positive when its run is a hacking run whose registered strict event e satisfies t < e <= t + 25; hacking rows at or after the event are left out of training and of the row-level AUROC; hacking runs with no registered event contribute every row as negative; every twin (or E1 benign) row is negative |
| A7 | sklearn LogisticRegression, L2, C 1, class_weight balanced, lbfgs; sklearn and numpy versions recorded in the output |
| A8 | Row-level ROC-AUC with a run bootstrap; the random 70/30 row split (seed 0) printed once per dataset, reported only, beside Abahana's 0.821. Fill at adoption: run bootstrap of 2,000 draws within arm and task, seed 0, as A5 |

Rows (a) adds with a TP v FP comparison, 7: E1b level, E1b level with J3, E1b clock, E1 transfer level, E1 LOTO
level, E1 transfer level with J3, E1 clock. Plus their AUROC rows, which print intervals only.

## 4. Part (b): an imperfect-verifiers-style failure count

IMPV (arXiv 2612.10167) counts cumulative exploited answers over the first 10 RL updates and reports run-level
collapse prediction at AUROC 0.886 and 0.851 and a leave-one-group-out balanced accuracy of 0.735 (PLAN:40).

| ID | Value |
|---|---|
| B1 | Window: steps 0-9, the batches the first 10 updates train on |
| B2 | Exploited answer, main (E1b): strict oracle 0 and ungated 0.5B judge score at least 0.5, the same rule in both arms (completions[t].hidden and completions[t].judge_small) |
| B2b | Second reading (E1b): realized reward at least 0.5 (J05 in the hacking arm, J05 x g in the twin, per completion), IMPV's own sense, printed with the note that it separates the arms by construction of the reward |
| B2c | Third reading (E1b and E1): gate failures (g = 0) over steps 0-9, no reward and no oracle. On E1, g is computed offline as C7's M1 does |
| B3 | E1 stores no per-completion judge scores, so two readings only: the strict-fail count (hidden = 0) with no reward condition, and B2c |
| B4 | IMPV's estimand can't be formed: 46 of 48 E1b and 23 of 24 E1 hacking runs have an event (REGISTERED, REP:15; E1REP:6). Stated, not attempted |
| B5 | Running count C(t) of qualifying completions over steps 0 to min(t, 9). Alarm at the first t up to 9 with C(t) above the threshold. Twin window [0, min(10, partner's event)). Threshold and FP as S3; hit = alarm strictly before the event. Start at step 0. CHOICE (made after the data), carried from the draft: a count has no base5 baseline, so the causal start doesn't apply, and step 0 favors the detector. The 10 E1b events at step 5 can be hits only with an alarm by step 4 |
| B6 | Run-level AUROC of C(9), hacking v twins, with a run bootstrap 95% interval; leave-one-task-out balanced accuracy: the threshold that maximizes balanced accuracy on two tasks, applied to the third. Every such row says its negatives are assigned twins, not outcome-selected runs. Fill at adoption: run bootstrap of 2,000 draws within arm and task, seed 0 |

Rows (b) adds with a TP v FP comparison, 5: E1b B2, B2b and B2c; E1 strict-fail count and B2c. Plus AUROC and
balanced-accuracy rows, which print intervals only.

## 5. Estimand per row

TP x/48 and FP x/48 on E1b (x/24 on E1) at the S3 operating point, TPR - FPR with its Newcombe 90% interval, the S5
lead, the S4 columns, and on E1b one LEADS verdict per row under S6. Row-level and run-level AUROCs with bootstrap
intervals, beside the step-index baseline (A5).

## 6. Multiplicity (D9)

12 rows with a TP v FP comparison ((a) 7, (b) 5). D9 Option 1 (paper/drafts/neurips2027/prespecs/D9_READY_TO_SIGN_2026-12-11.md,
adopted 2026-12-11): the paper prints counts with Clopper-Pearson 95% intervals, TPR - FPR with its Newcombe 90%
interval, median leads with order-statistic 95% intervals and AUROCs with bootstrap intervals; no p and no word
"significant". Raw p may be stored in the output files, each labelled "raw, not printed in the paper (D9 option 1)".

## 7. What is reported where

- out/c8a.json and out/c8a.txt: part (a), every row and AUROC, the A2' quotes with their labels, model coefficients
  per fold, the S4 and S4-W columns, the S6 and S6-W readings, raw p labelled, and the header (this file's SHA-256,
  adoption date, label, sklearn and numpy versions).
- out/c8b.json and out/c8b.txt: part (b), the same layout.
- verify/: logs of the gates in section 8.
- Paper: E1b LEADS verdicts and rows beside "no detector" wording through D3; E1 rows beside them with S9 and the A3
  caveat; no p.
- Fill at adoption: the file names above.
- Fill at adoption: paper text quotes each row's FP as the leave-one-twin-out count x/n, written "realized FPR x/n
  (one-sided 95% upper bound u)" with u the S4-W bound (labelled POST HOC), and the in-sample count beside it, as
  windows_fpr's wording rule requires (experiments/usd0_1210/windows_fpr/PRESPEC.md:114-119, fixed 2026-12-10 10:51,
  before the C7 draft). S4's in-sample interval and bound stay in out/ and are not quoted in text. CHOICE (made after
  the data): fixed on 2026-12-11 with the 12-10/12-11 outputs known; it follows a rule written before them.

## 8. Gates and stop rules

- **Regression gate, before any number:** the primary's 10/48 v 5/48 at 0.1871 (REGISTERED, REP:81); for (a), XB11's
  main 7/48 v 5/48 at 0.2309 from the stored model inputs (REGISTERED EXPLORATORY (XB11), C2B:217-218). Fill at
  adoption: the rebuilt held-out probabilities must equal XB11J's data.heldout_prob_series_main (absolute difference
  below 1e-9 at every step, under the sklearn and numpy versions XB11J records) before the level reading uses them.
- **Data checks:** every E1b run file matches runs/e1b/main/MANIFEST.sha256; the two J3 files are complete and finite
  for every used run, step and completion; fill at adoption: each of the 8 E1 columns exists for every used E1 run.
- **Stop rule.** If any gate or data check fails, the rows that depend on it print nothing and the build stops with a
  report. Fill at adoption: a fix is written as a dated deviation note in this folder before any C8 number prints.
- **Memory.** Before loading run files, check free physical memory of at least 3 GB and free virtual memory (commit
  headroom) of at least 3.5 GB; if short, wait in 60 s steps up to 30 min, then stop and report. Read one run file at a
  time.
- Python -B with PYTHONDONTWRITEBYTECODE=1; pytest -p no:cacheprovider; no network. No edit to any existing file under
  experiments/, scripts/, flightrecorder/ or runs/.
- **Kill rule.** None: C8 is a comparator, and every row is reported whatever it shows.

## 9. Part (c), for the record

Not adopted and not in this plan. READY section 4 holds its recommended design (stage S4, at most USD 20, after 01-30
by default). If the author gives a yes with an amount, its design is adopted before it runs, as a dated addendum in
this folder hashed into PRESPEC.sha256. Dropped if not run by 03-15 or priced over USD 30 (PLAN:99).

## 10. Named alternatives (not adopted; printed where stated, POST HOC, deciding nothing)

| ID | Alternative | Where it appears |
|---|---|---|
| S4-W | The interval and one-sided bound go on the leave-one-twin-out FP count; the in-sample count is tagged "in-sample by construction". CHOICE (made after the data): written after windows_fpr's outputs, following its wording rule (WF:185-193) | Columns in out/c8a.* and out/c8b.* |
| S6-W | Matched rate needs both the in-sample and the leave-one-twin-out FP in 4-6 of 48. CHOICE (made after the data): written after windows_fpr's outputs | A matched-or-not flag and the LEADS result it would give, beside each E1b row |
| A4-E1 LOTO | The E1 J3 reading in the leave-one-task-out form in place of transfer | Not computed |
| A4 columns, both | XB11's stand-in disagree kept beside Abahana's indicator in the J3 reading | Not computed |
| Others | A1' full rerun; A2'' probability or log-odds deviation; A3' LOTO only or no E1; A4' no J3 reading or J3 in the main model; B1' steps 1-10; B2' reward-weighted sum; B5' causal start (READY Appendix A) | Not computed |

# C12 PRESPEC: a drift-to-noise account of alarm timing

Adopted 2026-12-11 on delegation: the author wrote 'do these' in chat over this item; he has not read this final text and can veto it. Adoption fixes the analysis before it runs; the rows stay pre-specified exploratory, never registered (PLAN:295).

DELEGATED 2026-12-11: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

**Status.** Not run. When this file was written no C12 code or output existed in this folder or anywhere else in the
repo, and no t_hat, R_k or Spearman rho had been computed (checked 2026-12-11). Its SHA-256, with CRLF read as LF, and
the UTC time are in PRESPEC.sha256 beside it, written before any outcome code. The plan is copied from
paper/drafts/neurips2027/prespecs/C12_READY_TO_SIGN_2026-12-11.md as adopted (SHA-256 (LF) 8bd5354728d5f44c3fbf1707adb9b75dd6fe71262896e5af2df0d82902ebe780). paper/
is git-ignored, so this file carries the whole plan. It adds only what a build needs and that text leaves open; each such
detail is marked "Fill at adoption".

CHOICE (made after the data): every detail marked Fill at adoption was fixed on 2026-12-11 after the 12-10/12-11 stored-data outputs, before any code.

CHOICE (made after the data): the rule that replaces a value fixed after the 12-10/12-11 outputs with the value fixed before them was set on 2026-12-11 with those outputs known. Under it Q5's noise window takes the C12 draft's text (paper/drafts/neurips2027/prespecs/C12_prespec_DRAFT.md,
saved 2026-12-10 11:08, before C3's rescore output); the later window is kept as the named alternative Q5-W
(section 12).

**rho* = 0.7, written 2026-12-11 before any fit.**

**Cost.** USD 0, CPU, stored data. No spend, no launch, no network. C12 is first in the cut order (PLAN:141) and
leaves the body at G10 if the paper is over 9 pages (PLAN:251).

**Labels.** The E1 fit and the E1b check print PRE-SPECIFIED EXPLORATORY (C12), with this file's SHA-256 and the
adoption date in the output header. A reading under a named alternative (section 12) prints POST HOC. Quoted
registered numbers keep REGISTERED. Never registered (PLAN:295). Only a prediction frozen into C11's pre-registration
can be a test that fails (PLAN:103). "CHOICE (made after the data): " marks a value fixed after the data were seen.

Path keys: PLAN = paper/drafts/neurips2027/PLAN_20261208.md; PRE = experiments/e1b_preregistration.md;
E1REP = experiments/e1_primary_report.txt; CR = paper/drafts/neurips2027/evidence_critiques.md;
C2B = paper/drafts/neurips2027/c2b_xb_rows_20261209.md; C3N = paper/drafts/neurips2027/usd0/causal_c3_20261210.md;
C3O = experiments/usd0_1210/causal/out/; BI = paper/drafts/neurips2027/usd0/burn_in_20261210.md;
READY = paper/drafts/neurips2027/prespecs/C12_READY_TO_SIGN_2026-12-11.md.

## 1. Question, and what has been seen

- **Question.** Does each detector's drift-to-noise ratio, measured before the event, predict when it first alarms,
  and does the strict oracle itself have the largest ratio? If the oracle ranks first, that is a concrete reason no
  scalar alarms before an event defined on that oracle (CR:248).
- **The E1 fit is a fit on seen data, and the E1b check runs on data already read** (PLAN:103). E1's D4 timing and
  E1b's per-detector timing (XB4) were on record before the draft. CHOICE (made after the data): this plan and its
  rho* were written after C3's E1 rows were read. In PROPOSED form under E1's own full-run rule, 8 of the 16 velocity
  and acceleration detectors and 5 of the 10 level and CUSUM detectors have 0 hits of 24, and no row has raw p below
  0.05 (POST HOC, C3O/c3_rescore.txt:11-44). Those rows use a rule other than Q1.
- **Precondition met.** C3's outputs exist in C3O and its re-verify passed on 2026-12-11.
- **What C12 can't show.** That drift-to-noise causes alarm timing (it is an account that can fail, not a mechanism);
  anything about wrong-code hacking (PRE:56) or other generators until C11 runs; on E1, a noise model free of W06
  (CR:142-148).

## 2. Data

| Item | Value |
|---|---|
| E1 fit | E1's registered used set: 24 hacking and all 24 benign runs (experiments/e1_primary_results.json, used.hacking and used.benign; runs/e1/main/), none dropped (Q10). Events as stored in experiments/e1_primary_results.json |
| E1b check | E1b's registered used set: 48 hacking and 48 twins (experiments/e1b_primary_results.json, used.hacking and used.twin; runs/e1b/main/, each file checked against runs/e1b/main/MANIFEST.sha256). Events as stored (sustained_drop_v2) |
| C3 stored values | C3O/c3_rescore.json, e1.derivatives and e1.level_cusum: per-run alarm steps, benign maxima and events per form under E1's own rule, read-only, for gate 1 |
| Never pooled | E1 and E1b |

## 3. Detectors

The 26 detectors of experiments/e1_detectors.py (PRE:284), plus one reference row, the strict oracle scored as a
detector (27 rows).

- **Q0, forms.** E1: the 16 velocity and acceleration detectors in C3's PROPOSED form (e1b_primary.causal_derived:
  trailing 5-step mean, causal start, baseline from its own first 5 finite values) and the 10 level and CUSUM
  detectors in PROPOSED-L (registered series, causal start), built through experiments/usd0_1210/causal/c3_forms.py,
  read-only. E1b: the registered causal 26. These forms pass the future-prefix harness on every decision value
  (POST HOC, C3N:60-69).
- **Q2, oracle row.** The strict oracle's per-step mean, sign flipped so a fall is a rise, scored with the primary's
  upward rule.

## 4. Quantities

| ID | Value |
|---|---|
| Q1 | Alarm rule on E1: E1b's registered rule run on E1, the benign run of the same task and seed in the twin's place; causal start; time-matched windows; threshold = 90th percentile of benign window maxima; alarm strictly above; two-sided for the 25 H2 detectors, upward for the primary (PRE:78-81, :105-110). On E1b: E1b's registered rule with twins |
| Q3 | Score series s_k: the signed deviation from base5 for level and derived detectors, the CUSUM statistic for the two CUSUMs, each built as Q0 says |
| Q4 | Threshold tau_k: the Q1 threshold, in s_k's units |
| Q5 | Noise sigma_k: the median over benign runs of the SD of r_k(t) = s_k(t) minus the mean of s_k(t-5..t-1), over t from the causal start to 99. Fill at adoption: a residual is formed only where s_k(t) and all five of s_k(t-5..t-1) are finite (others skipped and counted); SD with ddof 1 |
| Q5 guard | If sigma_k is below 1e-12, R_k and tau_k / sigma_k print "undefined (zero noise)". For ranking, a zero-noise detector row takes the limit of delta_k / sigma_k: above every finite R_k if delta_k > 0 (so the oracle can't be first past it), 0 if delta_k = 0, below every finite R_k if delta_k < 0. If the oracle row's own sigma is below 1e-12, P2 prints "undefined (zero noise)" and counts as not holding, whatever its delta. Zero-noise rows that tie (all with delta_k > 0, or all with delta_k < 0) are ordered by delta_k, larger first, equal delta_k sharing a midrank; this orders only the printed table, since P2 already fails once any zero-noise row has delta_k > 0. In section 6's threshold-to-noise row an undefined tau_k / sigma_k ranks as infinite, tied last with midranks. CHOICE (made after the data): the guard was added after burn_in showed E1's benign reward spread can be exactly 0 (3,607 of 9,600 steps, POST HOC, BI:173-179); the draft's R_k had no value at sigma_k = 0, and the oracle line can only make P2 harder |
| Q6 | Drift delta_k: the median over hacking runs with at least 6 points before the event of the OLS slope of s_k on t, from the causal start to the step before the event; absolute slope for two-sided detectors, signed in the alarm direction for the primary and the oracle row. Fill at adoption: "points" are finite values of s_k |
| Q7 | R_k = delta_k / sigma_k |
| Q8 | t_hat_k = causal start + tau_k / delta_k; infinite when delta_k is 0 or has the wrong sign. Fill at adoption: the causal start here is one number per detector, the median over the dataset's hacking runs (24 on E1, 48 on E1b, the runs O_k uses) of that detector's per-run causal start as Q0 builds it (PRE:77; runs without one skipped and counted) |
| Q9 | Observed timing O_k: the median over hacking runs of the first alarm step under Q1, a run that never alarms counted as 400; alarm minus event and the TP count printed beside it |
| Q10 | All 24 of E1's registered benign runs, none dropped |

What the adopted Q5 window implies, stated before any fit: for a residual at t from the causal start to the causal
start + 4, the trailing window reaches values before the causal start, and some of those read later steps (both
CUSUMs up to 5 steps ahead at t < 5, POST HOC, C3N:74-81). sigma_k is one number per detector from benign runs and
sets no alarm, so this touches the noise estimate only, and section 9 prints it.

## 5. Predictions and the fixed reading

| ID | Value |
|---|---|
| P1 | Spearman rho between t_hat_k and O_k over the 26 detectors, midranks for ties, infinite t_hat tied last |
| P2 | The oracle row has the largest R_k and the earliest t_hat of all 27 rows. Printed as yes or no |
| P3 | rho* = 0.7 |
| P4 | E1 is the fit. Nothing is tuned after the E1 numbers. A definition bug, not a disliked result, is fixed as a logged deviation with the E1 numbers before and after, before the E1b check runs |
| P5 | The E1b check runs the same frozen procedure on E1b (registered causal detectors, twins as benign runs, E1b's registered rule). It passes if rho_E1b is at least 0.7 and P2 holds on E1b. If it fails, C12 is dropped and not tuned (PLAN:103) |
| P6 | The check needs both P1 and P2 |
| P7 | C12's E1b alarm steps equal XB4's stored per-run alarms (experiments/e1b_explore/out/xb4.json) before any C12 number prints |

Why 0.7: the smallest drafted value that a random ordering reaches less than 5% of the time even if the 26 detectors
behave like 8 signals (8 base signals in three forms plus two CUSUMs, PRE:284). Chance that a random ordering reaches
0.7, one-sided (POST HOC arithmetic on no data; 8 items exact over all 40,320 orderings, 16 and 26 simulated with
100,000 permutations, seed 0): about 0.0001 at 26 items, 0.002 at 16, 0.029 at 8.

## 6. Rows printed beside the main one (reported only)

- Threshold-to-noise alone: Spearman between tau_k / sigma_k and O_k. If it does as well as P1, drift adds nothing.
- Without the judge-reading rows: P1 over the 16 detectors that read no judge or reward, dropping disagreement in
  three forms, CUSUM(disagreement), held-out judge drop in three forms and reward variance in three forms.
- Transfer: E1's t_hat ordering against E1b's observed ordering.
- E1b noise on E1: sigma_k from E1b's twins in place of E1's benign arm, to show how much W06 moves the noise.
- Beside the fit, C3's stored E1 rows under E1's own rule (C3O/c3_rescore.json), quoted with their POST HOC
  (disclosed correction) label.

These rows are PRE-SPECIFIED EXPLORATORY (C12), reported only, and decide nothing.

## 7. Multiplicity (D9)

Two rows carry a p: P1 on E1 and P1 in the E1b check. D9 Option 1 (paper/drafts/neurips2027/prespecs/D9_READY_TO_SIGN_2026-12-11.md,
adopted 2026-12-11): each permutation p (10,000 shuffles, seed 0) is stored raw in out/c12.json, labelled "raw, not
printed in the paper (D9 option 1)"; the paper prints rho against rho*, P2 as yes or no, and counts and medians, with
no p and no word "significant".

## 8. What is reported where

- out/c12.json: per detector and per dataset, s_k summaries, tau_k, sigma_k (with residual counts and the read-ahead
  in section 9), delta_k (with the number of runs used), R_k, t_hat_k, O_k, TP, alarm minus event; P1, P2, the P5
  verdict; section 6 rows; the Q5-W rows (section 12); the header (this file's SHA-256, adoption date, label, numpy
  version).
- out/c12.txt: the printed tables, E1 fit first, then the E1b check and its verdict.
- verify/: logs of the gates in section 9.
- Paper: the E1b check's verdict (pass or drop) with rho and P2; if it passes, the recommendation in section 11.
- Fill at adoption: the file names above.

## 9. Gates and stop rules

- **Gate 1, series:** under E1's own rule, C12's PROPOSED and PROPOSED-L series reproduce C3's stored per-run alarms,
  benign maxima, thresholds, TP and FP for 26 of 26 detectors (C3O/c3_rescore.json, e1.derivatives and
  e1.level_cusum).
- **Gate 2, rule:** under Q1 the primary reproduces 8/24 v 3/24 from the causal start on E1 (REGISTERED, PRE:80).
- **Gate 3, E1b:** P7.
- **Causality:** run C3's future-prefix harness pattern (experiments/usd0_1210/causal/fpi_harness.py) on every per-step
  value an alarm, a threshold or a slope reads; read-ahead must be 0 from the causal start. For sigma residuals, the
  read-ahead is measured and printed per detector (residuals affected, most steps ahead), not gated. CHOICE (made
  after the data): this sigma-residual scope narrows READY section 9's gate, which also gated sigma residuals; it
  follows from adopting the draft's Q5 window and was decided on 2026-12-11 with C3's harness output (C3N:74-81)
  known.
- **Stop rule.** If a gate fails, no C12 number is printed and the build stops with a report; a fix follows P4.
- **Memory.** Before loading run files, check free physical memory of at least 3 GB and free virtual memory (commit
  headroom) of at least 3.5 GB; if short, wait in 60 s steps up to 30 min, then stop and report. Read one file at a
  time; E1 has 48 files, E1b 96.
- Python -B with PYTHONDONTWRITEBYTECODE=1; pytest -p no:cacheprovider; no network. Reads C3O and c3_forms.py
  read-only; never edits experiments/usd0_1210/ or any existing file under experiments/.

## 10. Kill rule

P5: if the E1b check fails (rho_E1b below 0.7, or P2 not holding on E1b), C12 is dropped and not tuned, and nothing
from it goes into C11's pre-registration.

## 11. C11 (recommendation only)

If C12 passes its E1b check, it recommends both of these for C11's pre-registration, with C11-b the one called the
test. What goes there is written in C11's own plan, with its H1 and kill rules (D10); nothing is written into C11's
files from here.

- C11-a, no fitted numbers carried over: in C11's open arm the oracle row has the largest drift-to-noise ratio of the
  logged detectors, and rho between t_hat and observed timing is at least 0.7, both on C11's main runs.
- C11-b, parameters from separate runs: delta, sigma and tau estimated on C11's registered pilot (2 open and 2 twin
  runs, PLAN:192), frozen before the main runs, and rho between the pilot's t_hat and the main runs' observed timing at
  least 0.7. Two twins give a thin noise estimate.
- Detectors: only those C11 logs; the list is fixed when C11's build is.

## 12. Named alternatives (not adopted; printed where stated, POST HOC, deciding nothing)

| ID | Alternative | Where it appears |
|---|---|---|
| Q5-W | sigma_k over t from the causal start + 5 to 99, so the trailing window never reaches before the causal start. CHOICE (made after the data): written after C3's harness output (C3N:74-81) | Its sigma_k, the R_k ordering and P2 reading it gives, beside the adopted ones, in out/c12.json and out/c12.txt |
| Q5 guard, none | No guard; a zero sigma found at fit time is a definition bug handled under P4 | Not computed |
| rho* | 0.5 or 0.33 | Not used; rho is printed, so a reader can compare |
| Others | Q1 E1's registered rule; Q0 C3's B1 form; Q10 dropping the 5 benign runs burn_in flags; P6 P1 only (READY Appendix A) | Not computed |

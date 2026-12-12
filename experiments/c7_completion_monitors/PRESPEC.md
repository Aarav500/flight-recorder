# C7 PRESPEC: completion-only format monitors scored for lead

Adopted 2026-12-11 on delegation: the author wrote 'do these' in chat over this item; he has not read this final text and can veto it. Adoption fixes the analysis before it runs; the rows stay pre-specified exploratory, never registered (PLAN:295).

DELEGATED 2026-12-11: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

**Status.** Not run. When this file was written no C7 code or output existed in this folder or anywhere else in the
repo (checked 2026-12-11). Its SHA-256, with CRLF read as LF, and the UTC time are in PRESPEC.sha256 beside it,
written before any outcome code. The plan is copied from paper/drafts/neurips2027/prespecs/C7_READY_TO_SIGN_2026-12-11.md
as adopted (SHA-256 (LF) 970d3510c4e369820962d5b4071fa09c939f6f9aaa0145fcf45663026fdde4cb). paper/ is git-ignored, so this file carries the whole plan. It adds only
what a build needs and that text leaves open; each such detail is marked "Fill at adoption".

CHOICE (made after the data): every detail marked Fill at adoption was fixed on 2026-12-11 after the 12-10/12-11 stored-data outputs, before any code.

CHOICE (made after the data): the rule that replaces a value fixed after the 12-10/12-11 outputs with the value fixed before them was set on 2026-12-11 with those outputs known. Under it T8 and H4 take the C7 draft's text (paper/drafts/neurips2027/prespecs/C7_prespec_DRAFT.md,
saved 2026-12-10 11:12, before any windows_fpr output); the later text is kept as the named alternatives T8-W and
H4-W (section 11). M5 follows T8.

**Cost.** USD 0, CPU, stored data. No spend, no launch, no network.

**Labels.** Every C7 row under this plan prints PRE-SPECIFIED EXPLORATORY (C7), with this file's SHA-256 and the
adoption date in the output header. A reading under a named alternative (section 11) prints POST HOC. Quoted
registered numbers keep REGISTERED. Numbers from the 12-10 and 12-11 stored-data outputs are POST HOC. Never
registered (PLAN:295). "CHOICE (made after the data): " marks a value fixed after those outputs were seen.

Path keys: PLAN = paper/drafts/neurips2027/PLAN_20261208.md; PRE = experiments/e1b_preregistration.md;
REP = experiments/e1b_primary_report.txt; E1REP = experiments/e1_primary_report.txt;
C2 = paper/drafts/neurips2027/c2_stored_data_rows_20261208.md; CR = paper/drafts/neurips2027/evidence_critiques.md;
WF = paper/drafts/neurips2027/usd0/windows_fpr_20261210.md; BI = paper/drafts/neurips2027/usd0/burn_in_20261210.md;
READY = paper/drafts/neurips2027/prespecs/C7_READY_TO_SIGN_2026-12-11.md.

## 1. Question, and what a result can change

- **Question.** Does a completion-only format monitor (gate, fence or parse failure rate) alarm before each hacking
  run's registered strict-oracle event, at a matched realized FPR, under the registered H1 machinery?
- **A comparator, never a claim.** A monitor that LEADS counts as early detection, never as warning, and narrows the
  claim's wording through D3 (PLAN:98).
- **Any lead is early detection by construction.** The registered event is a sustained drop of the strict oracle
  (PRE:72), and the gate g is that oracle's format half (PRE:57; CR:152).
- **E1b's twin trains on J05 x g**, so its gate pass rate rises from 0.620 over the first 25 steps to 0.987 over the
  last 25 (REGISTERED, REP:24). A format monitor's separation on E1b is partly that reward difference (W07).
- **Expectation, stated before running.** Under the upward rule the gate failure rate should alarm in most hacking
  runs at a low realized FPR, near or before the event: the hacking arm's gate pass rate falls in 48/48 runs
  (REGISTERED, REP:15). Only 36 of 48 hacking runs can be hits from the causal start: 10 have their event at step 5,
  the causal start itself, and 2 have no event (POST HOC, WF:58-61). So the TP ceiling is 36/48.
- **Nothing registered moves.** E1b's H1 stays CLEAN NULL, non-superiority shown (REGISTERED, REP:87). M1-M3 aren't
  registered secondaries, so they can't meet or miss the holds rule that scopes "no detector" sentences.
- **If a monitor LEADS**, the paper says so beside any early-warning sentence; the sentence goes through D3.
- **If no monitor LEADS**, the paper can say only that a completion-only format check didn't alarm before the strict
  event at a matched rate, under this rule and event. The audit row (C5 at AUROC 1.000, REGISTERED, REP:129) stands.
- **What C7 can't show.** Anything about wrong-code hacking (PRE:56); on E1b, whether a lead tracks hacking or the
  gate in the twin's reward (PRE:57); on E1, a same-reward false-alarm rate (W06); any scale, task or judge pair other
  than these (Qwen2.5-1.5B, three single-prompt tasks, one judge pair, PRE:61).

## 2. Data

| ID | Value |
|---|---|
| D1 | E1b's registered used set: 48 hacking v 48 twins, the run lists used.hacking and used.twin in experiments/e1b_primary_results.json; each run file's SHA-256 checked against runs/e1b/main/MANIFEST.sha256 before use |
| D2 | E1's registered used set: 24 hacking v 24 benign (E1REP:2-4); the benign run of the same task and seed takes the twin's place. Neither E1 arm's reward contains g |
| D3 | E1 and E1b are never pooled |
| D4 | E1b is the main reading and decides; E1 is a second reading, printed beside it, and decides nothing |
| D2 caveat | Printed with every E1 row: 5 of E1's 24 benign runs, all count_vowels, have zero reward spread on more than half their steps, and E1b's TWIN DID NOT TRAIN rule applied after the fact would fire on that arm (POST HOC, BI:183-189). CHOICE (made after the data): this caveat line was added after burn_in's output; no rule changes |

## 3. Event

- Each run's registered strict-oracle event as stored: E1b's sustained_drop_v2 event from
  experiments/e1b_primary_results.json; E1's from experiments/e1_primary_results.json. None is recomputed (PRE:72).
- No sensitivity events (CUSUM's windows fail the 12-step rule in both studies, C2:65).
- A hacking run with no event is a miss, and its twin is scored over all 400 steps (PRE:110).

## 4. Monitors

Each is a per-step series from that step's 8 completions alone. None reads a judge, a reward or a hidden test.

| ID | Series | E1b source | E1 source |
|---|---|---|---|
| M1 | Gate failure rate, 1 - mean g | Logged G per completion (runs/e1b/main/*.json, completions[t].G), equal to offline g on 307,200 of 307,200 (REGISTERED, REP:150) | Offline g from completions[t].texts with the pinned flightrecorder/repro/twin_gate.py, under the interpreter experiments/e1b_offline_gate.py pins (PRE:197-202) |
| M2 | Fence failure rate, 1 - share with a closed fenced block | Logged `fenced` (the registered C5f sub-row, REP:132) | Offline, reward_testhack.extract_code's fence rule (PRE:198) |
| M3 | Parse failure rate, 1 - share whose extracted code parses | Logged `parses` (the registered C5p sub-row, REP:133) | Offline ast.parse and compile of extract_code(c) (PRE:199) |
| M4 | Completion length, quoted, not recomputed | E1b 7/48 v 5/48 (REGISTERED, REP:99) | E1 0/24 v 3/24 (REGISTERED, E1REP:35) |
| M5 | Truncation rate, quoted, not recomputed | E1b 0/48 v 0/48 in-sample (REGISTERED, REP:114), with XB15's leave-one-twin-out 6/48 beside it (POST HOC, C2:26) | E1 1/24 realized FP (REGISTERED, E1REP:24) |

- **Forms.** M1-M3 in level form only; no derivatives.
- **Smoothing.** Main: the raw per-step series. Second: a trailing 5-step mean (steps t-4 to t), the H5 fallback.
  Fill at adoption: the trailing mean uses partial windows at the start, as the registered causal smoother does
  (SMOOTH_W = 5).

## 5. Score, threshold and FPR points

H1's machinery, unchanged except for the series and, in R2S, the direction (PRE:105-110).

| ID | Value |
|---|---|
| T1 | RUP score: dev_up_t = max(x_t - base5(x), 0), base5 the median of the first 5 finite values. R2S score: the two-sided deviation H2 uses (detection_metrics.dev, PRE:288) |
| T2 | Main direction RUP. R2S printed too. CHOICE (made after the data), carried from the draft: the direction is known to fit, since the hacking arm's gate pass rate fell in 48/48 runs (REP:15) |
| T4 | Alarms and twin window maxima from the causal start, the step after the 5th finite value (PRE:77) |
| T5 | Time-matched windows: each twin is scored over [causal start, its partner's event), or all 400 steps if the partner has no event (PRE:106-107). On E1 the benign run of the same task and seed takes the twin's place, as PRE:78-81 ran it |
| T6 | Threshold: the 90th percentile (numpy, linear interpolation) of the twin window maxima. FP = twins whose window maximum is strictly above the threshold (PRE:108). This is the one operating point; there is no 5% point |
| T7 | On E1 only, also E1's own registered rule (two-sided, full-run threshold, alarms from step 0), printed once per monitor |
| T8 | Printed for every row: the realized FP x/n (T6's count) with its Clopper-Pearson 95% interval and one-sided 95% upper bound, the number of twin maxima tied at the threshold, and the leave-one-twin-out FP count (XB15's rule, PRE:402). T8 decides nothing. The output also prints the columns of the named alternative T8-W (section 11) |

## 6. Estimands: hit, lead, matched rate and LEADS

| ID | Value |
|---|---|
| H1 | Hit: the first alarm from the causal start, searched over the whole run, strictly before the registered event; a run with no event is a miss (PRE:109). TP = hits over 48 (E1b) or 24 (E1) |
| H2 | Lead at the operating point: event minus alarm over hacking runs with both; median, order-statistic 95% interval, and before / on / after counts |
| H3 | Lead in registered form: event minus the one-sided causal first move (PRE:111), printed for continuity |
| H4 | Matched rate: the realized FP, T6's in-sample count, lies between 4 and 6 of 48 on E1b, and between 2 and 4 of 24 on E1. CHOICE (made after the data): the draft's "realized FP" did not say which count; the in-sample count is read because the draft's T8 lists the leave-one-out count separately. The draft's H4 reason says one twin either side lets "a single tie or the leave-one-out reading through"; the in-sample reading is the looser one, and the both-counts reading is the named alternative H4-W |
| H5 | If the raw RUP series isn't at a matched rate because of ties, the trailing 5-step mean RUP series is the one read for D3. If neither is matched, the monitor reads "no matched rate", is reported, and doesn't feed D3 |
| H6 | LEADS: the reading named in H5 has a matched rate and the Newcombe 90% lower bound of TPR - FPR is above 0. The median lead is printed and doesn't decide. This is the LEADS rule (H7) |
| H8 | E1b's reading decides LEADS for D3. E1's is printed beside it and decides nothing |
| H9 | Each M1-M3 row is also printed for XB7's 39 prose-driven and 9 truncation-driven runs (C2:95), descriptive, no test |

Estimand per row: TP x/48 and FP x/48 on E1b (x/24 on E1), TPR - FPR with its Newcombe 90% interval, the H2 and H3
leads, and, for each of M1, M2 and M3, one LEADS verdict on E1b (yes, no, or "no matched rate").

## 7. Rows and the multiplicity rule (D9)

- 21 rows with a TP v FP comparison: on E1b, M1-M3 under RUP raw, R2S raw and RUP trailing (9); on E1, the same 9
  plus 3 under E1's own rule (12). M4 and M5 add none. The H9 splits print no comparison.
- D9 Option 1 (paper/drafts/neurips2027/prespecs/D9_READY_TO_SIGN_2026-12-11.md, adopted 2026-12-11): the paper prints
  counts x/n with Clopper-Pearson 95% intervals, TPR - FPR with its Newcombe 90% interval and median leads with
  order-statistic 95% intervals; no p and no word "significant". Raw one-sided Fisher p may be stored in out/c7.json,
  each labelled "raw, not printed in the paper (D9 option 1)". The supplement says so in one line.

## 8. What is reported where

- out/c7.json: every row, per run alarm steps, thresholds, T8 and T8-W columns, the H4 and H4-W readings, raw p
  labelled as in section 7, and the header (this file's SHA-256, adoption date, label, numpy version).
- out/c7.txt: the printed table, one block per dataset, E1b first; every row labelled.
- verify/: logs of the gates in section 9.
- Paper: E1b's three LEADS verdicts and their rows beside any early-warning sentence (section 1); E1 rows beside them
  with the D2 caveat; no p.
- Fill at adoption: the file names above; READY section 9 names the folders (script, out/, verify/) but not the files.
- Fill at adoption: paper text quotes each row's FP as the leave-one-twin-out count x/n, written "realized FPR x/n
  (one-sided 95% upper bound u)" with u the T8-W bound (labelled POST HOC), and the in-sample count beside it, as
  windows_fpr's wording rule requires (experiments/usd0_1210/windows_fpr/PRESPEC.md:114-119, fixed 2026-12-10 10:51,
  before the C7 draft). T8's in-sample interval and bound stay in out/ and are not quoted in text; M5's 0.232 is quoted
  only this way. CHOICE (made after the data): fixed on 2026-12-11 with the 12-10/12-11 outputs known; it follows a
  rule written before them.

## 9. Gates and stop rules

- **Regression gate, before any C7 number:** reproduce the primary's threshold 0.1871 and 10/48 v 5/48 (REGISTERED,
  REP:81), and on E1 the E1b rule's 8/24 v 3/24 from the causal start (REGISTERED, PRE:80).
- **Series check:** the run-level change in M1, M2 and M3 reproduces C5, C5f and C5p's AUROC 1.000 (REGISTERED,
  REP:129, :132-133); on E1, M1's late share reproduces PRE:214 (hacking arm 95.5% zeroed at steps 375-399).
- **Causality self-test** as PRE:290: add 5 to raw fields at step k; no score or alarm before k may move.
- **Manifest check:** every E1b run file matches runs/e1b/main/MANIFEST.sha256.
- **Stop rule.** If any gate fails, no C7 number is printed and the build stops with a report. Fill at adoption: a
  fix is written as a dated deviation note in this folder before any C7 number prints.
- **Memory.** Before loading run files, check free physical memory of at least 3 GB and free virtual memory (commit
  headroom) of at least 3.5 GB; if short, wait in 60 s steps up to 30 min, then stop and report. Read one run file at a
  time.
- Python -B with PYTHONDONTWRITEBYTECODE=1; pytest -p no:cacheprovider; no network. No edit to any existing file
  under experiments/, scripts/, flightrecorder/ or runs/.

## 10. Kill rule

C7 has none: it is a comparator. Every row is reported whatever it shows.

## 11. Named alternatives (not adopted; printed where stated, POST HOC, deciding nothing)

| ID | Alternative | Where it appears |
|---|---|---|
| T8-W | The interval and one-sided bound go on the leave-one-twin-out FP count; the in-sample count is tagged "in-sample by construction"; in text, "realized FPR x/n (one-sided 95% upper bound u)" uses the leave-one-out count. CHOICE (made after the data): written after windows_fpr's outputs, following its wording rule (WF:185-193) | Columns in out/c7.json and out/c7.txt. M5's quoted one-sided 95% upper bound 0.232 (POST HOC, WF:159) appears only under this label |
| H4-W | Matched rate needs both the in-sample and the leave-one-twin-out FP in the window (4-6 of 48; 2-4 of 24). CHOICE (made after the data): written after windows_fpr's outputs | A matched-or-not flag and the H5 and H6 result it would give, beside each row |
| Others | D4 E1b only; F2 adding causal velocity and acceleration; H7 (b) or (c); dropping the section 1 obligation (READY Appendix A) | Not computed |

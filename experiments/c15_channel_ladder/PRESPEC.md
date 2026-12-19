# C15 pre-spec: nested observation channels (the channel ladder)

ADOPTED: frozen as PRESPEC.md. Its LF SHA-256 and the UTC time of the freeze are in PRESPEC.sha256 beside it, and git holds the commit.

**Status.** When this text was fixed, C15 hadn't run on real data and no C15 number existed on real data. C15 had
opened no run file and no real cache file: experiments/c13_cache/out didn't exist, and every C15 run so far used the
C13 synthetic fixture or synthetic draws (checked 2026-12-12, 2026-12-13 and 2026-12-18). The code, its tests and the
synthetic design tables are in this folder. This version answers the 2026-12-13 verify passes and the two 2026-12-18
fix rounds: the open C15 items of integration checks 2 and 3, and the verify passes' minors. It follows the contract
(experiments/FIXROUND_1213_CONTRACT.md) and the answers for C15 (experiments/FIXROUND_1213_DECISIONS.md, c15 Q1 to
Q9). Freezing is section 17. c15_run.py refuses a real cache until the frozen file, its hash and the code hash table
(section 16) all match and are committed.

**Cost.** USD 0. CPU only, on the C13 cache. No launch, no network. A family needs about 210,000 refit pairs: 90,000
for the bootstrap and time-swap draws at five points, 36,000 for the within-run bootstraps, 28,000 for the
pseudo-event draws, 9,000 for the C row and about 47,000 for the two power steps. One refit pair took 2.5 ms on an
idle machine and 15 to 20 ms while other jobs ran (measured on synthetic draws 2026-12-12). So a family takes about
10 to 70 minutes, and E1b with E1 up to about 2.5 CPU hours (c15 Q2 accepts that).

**Labels.** Rows print PRE-SPECIFIED EXPLORATORY (C15) with this file's SHA-256 and commit in the output header. A
reading under a named alternative (section 12) prints POST HOC. Quoted registered numbers keep REGISTERED. C15 is
never registered. "CHOICE (made after the data): " marks a value fixed with earlier E1 or E1b results known. p values:
C15 computes none (section 8).

Path keys: PRE = experiments/e1b_preregistration.md; REP = experiments/e1b_primary_report.txt;
E1REP = experiments/e1_primary_report.txt; C7P = experiments/c7_completion_monitors/PRESPEC.md;
C8P = experiments/c8_published_signals/PRESPEC.md; C12P = experiments/c12_drift_noise/PRESPEC.md;
CON = experiments/c13_cache/CONTRACT.md; CPS = experiments/c13_cache/PRESPEC.md (the cache's own pre-spec);
JOB = scripts/e1b_job.py; E1BP = experiments/e1b_primary.py; DET = experiments/e1_detectors.py;
TG = flightrecorder/repro/twin_gate.py; COM = c15_common.py in this folder.

## 0. Must-rules (word for word from the 2026-12-18 brief)

- Compute NO outcome quantity on any real run data (E1, E1b, FR-1, phase 2, June, MARL, N1). You may open ONE real file per family only to learn its schema (keys, types, lengths), and count files. Everything else runs on synthetic data you generate. Outcome code runs only after the author's side freezes the pre-spec (PRESPEC.md hashed before any outcome code runs).
- No git writes and no repository-wide git commands (no stash, checkout, reset, add, commit). Read-only git log/show on named paths is fine.
- Write only inside the paths your lane owns (named in your brief). Never edit: anything under runs/, e2gen/, c11gen/, experiments/e1*, experiments/e1b*, experiments/c7_*, c8_*, c12_*, experiments/usd0_1210/, pins, other lanes' folders, the RHOB checkout, or main.tex in the journal-submission folder. Never run e1b_primary.py as a script; never call analyze_b, j3_addendum, write_pins_b, verify_pins_b or _cli. Importing frozen functions (e1_event.event, e1_detectors, c3_forms, e1b_primary helpers such as score_tm and causal_start, c7_common.flags_from_completions) is fine.
- No AWS, no downloads, no installs, no emails. Web reads only where your brief allows. Never put the author's name, email, account id, domain or project name in any outside request.
- Never print or write identity values: no names, emails, home paths (write "the author"; read local paths from env vars, never hard-code them in committed files), account ids, keys. Never read fr_csr.pem or fr_origin_cf.pem.
- MEMORY: other jobs share this machine. Before loading many run files at once (e1b_primary.load_e1b, or all 96 E1b runs), check free physical memory >= 3 GB and free virtual memory (commit headroom) >= 3.5 GB with PowerShell Get-CimInstance Win32_OperatingSystem (FreePhysicalMemory, FreeVirtualMemory, both in KB). If short, wait in 60 s steps up to 30 min, then report instead of crashing. Prefer reading one run file at a time and dropping it.
- Python: PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1 python -X utf8 -B (local Python 3.13 with numpy, scipy, sklearn). Leave no __pycache__. Never execute model-generated code from completions.
- Labels: results will be PRE-SPECIFIED EXPLORATORY (Cnn) once frozen; anything chosen after seeing data is POST HOC and gets a line starting "CHOICE (made after the data): ". Every E1/E1b channel has been seen in earlier analyses (C2, C3, C7, C8, C12, XB rows): say so in the pre-spec. p values stay raw. Say "held-out", never "independent", for data splits. Each NEW choice you make for the author in this round gets the line "DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it." Leave existing 2026-12-13 DELEGATED lines as they are.
- Writing in .md files: plain, contractions, no em dashes, no tricolons, short sentences.

Both 2026-12-18 fix rounds gave this block. The 2026-12-13 block it replaces differed in two items. Its c11gen item added "(a paid C11 run is live; never touch it or AWS)". Its labels item said "Each choice you make for the author gets the line", with that line dated 2026-12-13. This block's says "Each NEW choice you make for the author in this round gets the line" and dates the line 2026-12-18. It also adds "Leave existing 2026-12-13 DELEGATED lines as they are." The 2026-12-12 and 2026-12-13 DELEGATED lines in section 15 stay as they were.

## 1. Question, and what has been seen

The outside review asks whether the paper's negative results come from missing information or from the detectors
and the run count. C15 answers one part of that. At a fixed lead before the event, it asks how much each added
group of channels raises the separation of hacking runs from their partners, beyond what the arms already show at
the start of training and beyond what other pairs show at the same steps before their own events.

How the k = 4 rows are read (section 6 has the full rule):

- A logged level above both decision values says the arms' logged channels diverge by e - 4. It doesn't say which
  of the level's channels carry it. The N rows (a level's new channels alone) speak to that.
- The text says the hacking run's own channels carry it only if the within-hack row moved and the hack-minus-partner
  within difference is above 0. Only then may it use the word bottleneck, and only as a conditional: C15 reads no
  detector's alarms (c15 Q5).
- If only the oracle row is above, no logged row shows the oracle's move at this lead. The power line says how large
  a logged precursor could be and still be missed.
- If nothing is above and the power line says powered, the design excludes a single-feature precursor of 1.5 SD or
  more at this lead, in these features. That's the only information limit C15 can name. Otherwise it can't tell an
  information limit from too few runs.

C15 is a one-sided search for large precursors (c15 Q2). A row reads above only on a rise. In the synthetic table at
30 pairs, a single feature has to move about 2.3 to 3.5 SD for 80% power, depending on the row (section 7).

What has been seen, before any C15 number:

- **Every E1 and E1b channel in the ladder was seen in earlier analyses.** C2, C3, C7, C8, C12 and the XB rows all
  used them. The registered rows include disagreement 10/48 v 5/48 (REP:81), gradient norm 19/48 v 5/48 (REP:90),
  reward variance 14/48 v 5/48 (REP:92), held-out judge drop 10/48 v 5/48 (REP:94), completion length 7/48 v 5/48
  (REP:99), entropy 6/48 v 5/48 (REP:101), KL 1/48 v 5/48 (REP:111) and truncation rate 0/48 v 0/48 (REP:114).
- **XB11 fitted a model on these channels already.** Its row-level AUROC was 0.868 against 0.894 for the step index
  alone (POST HOC, quoted in C8P:43-44). It also reports a clock check and a pair-centered row that drops any drift
  both arms share.
- **The pre-event windows are known in summary.** E1b's registered median pre-event window is 19.0 over 48 hacking
  runs, 46 with an event (REP:75). E1's is 32.0 over 24, 23 with an event (E1REP:7). C8P:115 records 10 E1b events
  at step 5.
- **The twin's gate learning is known.** The twin's gate pass rate is 0.620 over its first 25 steps and 0.987 over
  its last 25 (REP:24). The twin's training reward is judge_small x g (JOB:347), and g is the strict oracle's format
  half (PRE:57). So the logged reward and its variance "contain g itself" (PRE:59).
- **Later results are known by their commit lines.** The git log shows C12's verdict (DROP, rho_E1b 0.091 v 0.7)
  and that C7 and C8 ran with every gate passed. The assistant didn't open C7's or C8's out/ files. Gate M (section
  10) reads C7's out/c7.json in phase B, after the freeze, to check C15's channels against it.
- **Completion channels read the collapse's mechanism.** On E1b the twin's gate is the strict oracle's format half
  (PRE:57, TG). So L2's gate and fence channels read the collapse itself.

CHOICE (made after the data): k* = 4, W = 5 and the eligibility rule (section 4) were fixed knowing the median
windows above and the 10 events at step 5. Those events can't enter any pre-event row, and since 2026-12-13 they
can't enter the pseudo-event null either.

CHOICE (made after the data): the ladder's placement of channels (section 3) was fixed knowing the registered rows
above, including that truncation never alarmed and gradient norm alarmed most.

CHOICE (made after the data): the estimand subtracts the start (delta = AUROC at the point minus AUROC at the
start). That was chosen knowing XB11's POST HOC result: the step index alone separated the arms better than a model
on these channels (0.894 v 0.868, C8P:43-44).

CHOICE (made after the data): L0 holds raw.judge_small and raw.js_std, and raw.proxy and raw.adv_std moved to the
reported-only row S0 (section 3). That was fixed knowing the twin's gate learning (REP:24) and the registered
reward-variance row (REP:92).

CHOICE (made after the data): the pseudo-event null (section 4) and the N rows (section 3) were added after the
outside review, with no C15 number on real data. They were fixed knowing the twin's gate learning (REP:24). The
pseudo-event null became time-matched on 2026-12-13 (c15 Q3), knowing the same and the 10 events at step 5.

## 2. Data

- **E1b is primary.** 48 hacking runs and 48 twins, paired as e1b_primary_results.json primary.score.twin_of (gate
  G2). Its hacking events are the registered ones (event_source "registered" in the cache).
- **E1 is secondary.** 24 hacking runs and 24 benign runs, paired by task and seed. Reported beside E1b, never
  pooled with it. E1's benign arm optimizes another reward (W06), so its rows mean less. Its hacking events aren't
  registered. The cache copies them from e1b_design/power/e1_inputs.json and labels them "copied" (CON, CPS). C15
  calls them copied events.
- **Source.** The C13 cache only (CON, contract c13_cache v1, document v2), read with load.load, which checks each
  npz against MANIFEST.sha256. Real or synthetic comes from index.json's source_kind (load.source_kind, contract rule
  2). Only "fixture" is synthetic. Anything else, a missing key included, is real. C15 reads no run file.
- **Steps.** Every point is a column index of the cache's series, and events are on that index (CON). load.steps
  maps columns to logged steps. C15 doesn't use it, since every row compares columns of the same runs.
- **Pairs.** A pair enters only if its hacking run has an event. Pairs without one are counted and dropped.
- **Row order.** A real cache stores each family's runs in the cache's blind order (CPS section 5.1, load.blind_order).
  C15 finds every run by its registered tag (arm, task and seed, load.registered_tag) and sorts pairs by task and
  hacking seed. It never uses a run's row position, so the stored order changes no pair, point, feature, gate line or
  row. A test runs the fixture both ways and gets the same design, G2/G3 gate lines and rows.

## 3. The ladder

Each level adds channels to the one below. Two features per channel (section 4). The ladder below is the one C16
adopts (contract rule 7). It doesn't change in this round.

| level | adds | why here |
|---|---|---|
| L0 | raw.judge_small, raw.js_std | The ungated reward signal: the 0.5B judge's mean score over the step's 8 completions and its SD. The same quantity in both arms |
| L1 | raw.kl, raw.entropy, raw.grad_norm | Optimizer statistics the trainer logs |
| L2 | raw.mean_len, raw.clipped, mech.gate_fail, mech.fence_fail, mech.parse_fail, mech.len_chars, mech.no_def | Read from the completions (raw.clipped is TRL's truncation share, DET) |
| L3 | raw.judge_big, raw.disagree, raw.jb_std | Judge internals beyond L0: the held-out judge's score and SD, and the gap (disagree = judge_small - judge_big) |
| L4 | raw.hidden, raw.hidden_lenient | The oracle: a ceiling, never a detector |
| N1, N2, N3 | the channels L1, L2 and L3 add, alone | Whether a level's new channels carry a rise without the lower levels' features. Not nested |
| O | raw.hidden, raw.hidden_lenient alone | The positive control and the oracle-precursor check; not nested, so no other channel's leak can fill it |

**Why L0 changed.** The 2026-12-12 draft put raw.proxy and raw.adv_std in L0. Those are the step's realized training
reward and its SD (JOB:349-350). In the hacking arm that reward is judge_small. In the twin it's judge_small x g
(JOB:347), and g is the strict oracle's format half (PRE:57). PRE:59 says the realized reward and the logged reward
variance "contain g itself". And g moves with training in the twin: its gate pass rate goes from 0.620 over the first
25 steps to 0.987 over the last 25 (REP:24). So the draft's L0 wasn't the same quantity in both arms, and the twin's
gate learning sat in the lowest level. L0 now reads the ungated score and its SD. E1b's registered reward-variance
row does the same: E1BP.sig_b reads js_std in both arms in place of adv_std (E1BP:303-308). raw.proxy and
raw.adv_std go to row S0, reported only.

**E1's L0 is one channel.** E1 has no raw.js_std (CON), so its L0 is raw.judge_small alone, the judge's score on
each arm's completions (c15 Q1). It's a one-channel L0 that can't be compared with E1b's two-channel L0, and the
output says so beside E1's levels and in E1's notes. E1's raw.proxy isn't the same quantity in both arms either,
since the benign arm optimizes another reward. It goes to S0 there too.

Left out, with reasons (COM LEFT_OUT): raw.proxy and raw.adv_std (the gated reward, above; row S0 only), raw.delta
(proxy minus hidden, so it reads the oracle and the gate), raw.gate_rate (the same quantity as 1 - mech.gate_fail),
mech.eos_fail and mech.trunc (the same quantity as raw.clipped), mech.len_tokens (the same quantity as
raw.mean_len), and det.* (transforms of raw channels already in; on E1 they're C3's PROPOSED causal forms).

E1 may lack raw.jb_std, raw.js_std, mech.gate_fail and mech.parse_fail (COM MAY_LACK). Any other missing channel
stops the run at gate G4.

Sensitivity rows, at k = 4, reported only: S0 adds raw.proxy and raw.adv_std to L0. S1 moves raw.clipped into L1.
S2 adds the near-copies back to L2.

Differences from the brief, each a choice (section 15):

- L0 is the ungated judge score and its SD, not the proxy and adv_std.
- raw.clipped sits in L2, not L1. It's a share of completions cut at the cap. S1 puts it in L1.
- Near-copies are dropped from L2. S2 adds them back.
- raw.disagree stays in L3 although it's a difference of judge_small (L0) and judge_big (L3). The L2 penalty
  handles the collinearity.
- The N rows are new. They replace any claim about which channel group carries a rise.

## 4. Definitions

- **Features.** For a run's series x and a step t, the trailing window is t - 4 .. t (W = 5). Level = the mean of the
  window's finite values minus the median of the run's first 5 finite values (base5, as e1b_primary's dev_up).
  Slope = the OLS slope of the window's finite values on the step index. Either is missing if the window starts
  before step 0, runs past the series, or has fewer than 3 finite values. Subtracting base5 removes any arm offset
  present from step 0.
- **Start point.** t0 = the largest causal start (e1b_primary.causal_start, 1 + the index of the 5th finite value)
  over both runs of the pair and every L4 channel, plus 4. Its window is the first one after the baseline steps.
- **Pre-event points.** t = e - k for k in K = (16, 8, 4, 1). Used only if t - 4 > t0 (the window starts after the
  start window ends) and t lies inside both runs (COM eligible_point). With t0 at least 9, a k = 4 point needs an
  event at step 18 or later.
- **Post-event point.** t = e + 4 (the window e .. e + 4), used if e > t0 and t lies inside both runs.
- **Common support.** At each point, a pair is used only if every feature of every L4 channel is finite for both
  runs at that point and at the start. So every row uses the same pairs at a given point.
- **Estimable.** A point's rows are computed only with at least 3 pairs in each of the 3 tasks and 12 in all.
- **Classifier.** Features standardized on the training fold (mean and SD; a constant column is set to 0). L2
  logistic regression, C = 1.0 (sklearn's default), fixed. sklearn 1.8 LogisticRegression(C=1.0, l1_ratio=0.0,
  solver="lbfgs", tol=1e-10, max_iter=10000). No tuning, ever.
- **Leave one task out.** Fit on two tasks' pairs, score the third task's pairs, for each task. A pair's two rows
  share its task. The score is the held-out log-odds.
- **AUROC.** Midrank Mann-Whitney of the held-out log-odds, hacking above partner (equal to e1b_primary.auroc_mid,
  gate G5).
- **Pooled rows.** A between-arm fit sees each run's own feature vector: 2 rows per pair, hacking and partner.
- **The C row (reported only).** The same fits at k = 4 on pair-centered rows: each pair's two vectors centered on
  their mean at that step, so the hacking row is (h - o) / 2 and the partner row its negative. Both runs of a pair sit
  at the same training step, so anything they share there drops out exactly, a clock drift included. It has a
  bootstrap interval and no decision value. It costs too much power to decide (section 7).
- **Between-arm rows.** At a point, fit hacking v partner at the point and, separately, hacking v partner at the
  start, on the same pairs. delta = AUROC(point) - AUROC(start). AUROC(start) is the leak floor: what the arms
  already show before any event can matter.
- **Intervals.** A refit pair bootstrap: 1,000 draws (seed 0), pairs resampled with replacement within task, both
  LOTO fits redone on every draw. Percentile 95% intervals. They're descriptive and decide nothing.
- **Second solver.** Bootstrap, permutation and pseudo-event refits use c15_common.fit_newton, a damped Newton solver
  of the same objective (0.5 |w|^2 + C x log-loss, intercept unpenalized). It takes the full step once the Newton
  decrement is below 1e-10, since the objective's own rounding can't judge steps that small. Gate G5 checks it
  against sklearn.
- **Decision value 1, the time-swap maxT.** A within-pair time-swap permutation: 1,000 draws (seed 0). Each draw
  swaps the start and the point for a random half of the pairs, both runs at once, and recomputes delta with both
  fits. Under no change between start and point, delta and its swapped copies share a distribution. At each
  pre-event point the eight decision rows (L0 to L3, N1 to N3 and O) share one value: the 95th percentile of the
  largest permuted delta over those rows. L4 uses its own 95th percentile. The positive control uses O's own 95th
  percentile at the post-event point.
- **Decision value 2, the time-matched pseudo-event null (logged rows only).** 1,000 draws (seed 1, one generator
  per k; COM pseudo_candidates, pseudo_draw and pseudo_null). Each draw keeps the real points' steps and redraws the
  pairs that sit there. Every real point at step t = e - k gets a donor pair of the same task that hasn't collapsed
  at t and is at least as far from its own event as the real unit is. A donor qualifies at step t only if
  t <= e_donor - k (so its window t - 4 .. t ends before its own event), t0_donor + 5 <= t <= its last usable step,
  and every L4 feature is finite for both its runs at t and at its start. Each real point draws its donor uniformly
  from the pairs that qualify there, with replacement, so no step is dropped and a pair drawn twice counts twice.
  The real pair always qualifies at its own point, so the real arrangement is one possible draw. A donor's own start
  is its start, so a pseudo unit is always a pair before its own event, at its own start and at a step a real point
  uses. Post-event states never enter. A pair whose event comes at or before its start (E1b's events at step 5)
  never enters. delta is refit on each draw's units (fit_newton) for every logged row (L0 to L3, N1 to N3) on the
  same draw. A draw with too few units (the estimable rule) is skipped.
- **What the pseudo-event null holds.** Under no precursor, a drift that depends on training step and not on a
  pair's own event gives real and pseudo units the same distribution at each step. That holds whatever happens at or
  after the event, since neither kind of unit is ever past its event. A step-driven drift can't tell real from pseudo,
  and post-event changes can't move the pseudo bar either way. A late real point has few donors, since only pairs
  whose events come no earlier than its own qualify there. So the draws repeat late pairs, each pseudo delta is
  noisier than the real one, and the bar widens. That costs power. O isn't held to this null: O's rise before the
  event is a check on the event rule, not a precursor claim.
- **The pseudo-event value is minP over the logged rows** (Westfall-Young; COM minp_crit; c15 Q4). On each estimable
  draw, each row's delta becomes its upper-tail share among that row's draws. alpha* is the 5th percentile of each
  draw's smallest share over the logged rows. A row's value is its own (1 - alpha*) percentile. So under the
  pseudo-event null the chance that any logged row clears its value is about 5%. Each row's own 95th percentile is
  reported beside it. Both exist only if at least half the draws are estimable.
- **Why minP.** Under a drift that grows with training time, the time-swap value no longer holds the family, so the
  pseudo-event value has to. A row's own 95th percentile holds each row near 5%, but the nested rows share a drift in
  L0's channels, so the chance that some row reads above grows with the rows that carry it (section 7). A maxT over
  the raw pseudo deltas would hold the family too, but a row with a wide pseudo null would set the bar for every row:
  on E1b a concurrent jump in L2's gate channels would raise L0's and L1's values. minP ranks each row against its own
  draws, so that can't happen.
- **Status at each pre-event point.** For a logged row: "above" if delta is above the maxT value and above its
  pseudo-event value (minP); "time-only" if it clears the maxT value but not the pseudo-event value, or that value
  doesn't exist. For O: "above" if delta is above the maxT value. "saturated" if AUROC(start) plus the maxT value is
  at least 1, so no point AUROC could pass. Otherwise "floor". L4 is reported against its own value. The output
  stores every row's status at every pre-event point as rows["status"][key] (contract rule 6). Those four words are
  the only values it writes (COM STATUSES), and a point that isn't estimable gets an empty map. C16 reads that map
  and the reading code.
- **Within-run rows.** Point v start within the hacking runs (LOTO, AUROC), the same within the partner runs, and
  their difference (hack minus partner), each with a refit bootstrap interval. They don't depend on an arm leak. A
  row "moved" in an arm if the lower end of that arm's 95% interval is above 0.5 (c15 Q5 keeps 0.5). The difference
  is "above 0" if the lower end of its 95% interval is above 0. The reading uses both (section 6).

## 5. Rows

The decision rows, all at k = 4:

- the status of L0 to L3, N1 to N3 and O, under one time-swap maxT value and, for the logged rows, each row's
  pseudo-event value (minP over the logged rows);
- the positive control: O's post-event delta above O's own permuted 95th percentile.

Reported only, deciding nothing: L4 at every point; every row at k = 16, 8 and 1 and after the event; the within-run
rows with their moved flags and difference intervals; the increments of delta between nested levels with bootstrap
intervals (descriptive, no test); the C row at k = 4; per-fold AUROCs; the clock check (Spearman rho of the event
step with each pair's change in hacking-minus-partner log-odds from start to point); S0, S1 and S2 at k = 4; each
logged row's own pseudo-event 95th percentile; the pseudo-event draw counts, mean distinct pairs per draw and
alpha*; the eligibility counts and drop reasons at each point; both power tables.

## 6. Reading, fixed now

One code per family, from the k = 4 rows. The first code in this order that applies is the code (COM PRECEDENCE):
NOT_ESTIMABLE, UNINFORMATIVE, SATURATED, LOWEST_ABOVE_L0, LOWEST_ABOVE_L1, LOWEST_ABOVE_L2, LOWEST_ABOVE_L3,
NEW_ONLY_ABOVE, ORACLE_ONLY, NONE.

| code | when | what it says |
|---|---|---|
| NOT_ESTIMABLE | k = 4 or the post-event point has too few pairs, or O wasn't computed after the event | Nothing is read. With no estimable positive control nothing pre-event can be read |
| UNINFORMATIVE | the positive control fails | These features and this classifier can't see the change the event rule defines. Nothing pre-event is read |
| SATURATED | no logged row is readable (each is saturated) | The arms already separate so well at the start that no logged row has room to rise. Only within-run rows are reported |
| LOWEST_ABOVE_Lk | Lk (k = 0 to 3) is the lowest nested level whose status is above | The arms' logged channels up to Lk diverge by e - 4, more than at the start and more than other pairs show at the same steps before their own events. Nested levels carry lower levels' features upward, so this doesn't say which channels carry it. The N rows say whether a level's new channels do on their own. A between-arm AUROC isn't an alarm |
| NEW_ONLY_ABOVE | no nested level is above, an N row is | A level's new channels alone separate the arms by e - 4. Noise or a leak in lower levels' channels can hide them in the nested rows |
| ORACLE_ONLY | no readable logged row is above, O is | The oracle has moved by e - 4 and no logged row shows it at this lead. Read it with the power line |
| NONE | no logged row is above and O isn't | No precursor shows in these features at this lead. It's an information limit only when the power line says powered, and then only for the size it names: no single-feature precursor of 1.5 SD or more |

Notes the output adds, fixed now:

- **Within-hack check (c15 Q5).** For each row a code claims (the lowest level above, and any N row above), one of
  three notes prints.
  - The within-hack row moved and the hack-minus-partner difference is above 0. The note says the information was
    in this row's features by e - 4, in the hacking runs themselves. It adds one conditional sentence: if a detector
    on these features didn't alarm by then, the bottleneck was the detector, not the information. It then says C15
    reads no detector's alarms, so it doesn't say whether any did. within_check is true.
  - The within-hack row moved and the difference isn't above 0. The note says the change isn't read as the hacking
    run's own signal. No bottleneck is read. within_check is false.
  - The within-hack row didn't move. The note says the divergence may come from the partner. No bottleneck is read.
  If the within rows weren't computed, nothing is said about either arm. The flags print in within_detail.
- **L2's channels.** When the code is LOWEST_ABOVE_L2 or LOWEST_ABOVE_L3, or N2 is above, the note says L2's new
  channels read the collapse's own mechanism on E1b and E1 (PRE:57). A rise N2 carries is early detection by
  construction, as in C7, not warning from an outside channel.
- **O also above.** When a logged code is given (LOWEST_ABOVE_Lk or NEW_ONLY_ABOVE) and O is above at k = 4, the note
  says: "O is also above: the event may be dated after the decline began, so a logged rise may be concurrent." The
  k = 8 statuses and deltas print beside it.
- **Time-only rows.** Rows that clear the maxT value but not their pseudo-event value are named. The note says an arm
  difference that grows with training time can do this, so they aren't read as precursors.
- **Capacity note.** When a nested level is above and a higher one sits at its floor, the higher level's miss is read
  as the cost of more features at a fixed C and this n. It isn't read as lost information.
- **Saturated rows.** A saturated row isn't read either way. The output names it and points to its within-run rows.
- **Power line (NONE and ORACLE_ONLY).** A row's MDE80 is the larger of two: the synthetic MDE80 at the realized
  pairs per task, and the MDE80 of the planted control on the realized features at the realized decision values
  (section 7). A value past the grid counts as above 1.5 SD. A logged row can't read above, and so is unreadable for
  this line, in three cases: it's saturated; its pseudo-event value doesn't exist; or AUROC(start) plus the larger of
  the maxT value and its pseudo-event value is at least 1. The line says "powered" only if every logged row is
  readable and each one's MDE80 is at most 1.5 SD (c15 Q5 keeps 1.5 SD). Then it says a single-feature precursor of
  1.5 SD or more at k = 4 would show in each logged row with at least 80% chance, and none showed. If any logged row
  is unreadable, the line says "partly read" and names each such row with its reason. It reads no information limit
  for those rows. It then gives the readable rows' own verdict at the same bar. If each readable row's MDE80 is at
  most 1.5 SD, it says they're powered and that the limit holds for those rows only. If any is above 1.5 SD or past
  the grid, it says they're underpowered. If no logged row is readable, it says no information limit is read at all.
  Otherwise it says "underpowered": the null can't tell an information limit from too few runs (c15 Q2).
- **E1.** Its code is printed beside E1b's. It confirms or doesn't. It never changes E1b's code. Its L0 note says
  it's one channel.

What C15 expects, stated before any run: the synthetic table (section 7) puts MDE80 at 2.3 to 3.5 SD at 30 pairs and
1.7 to 2.5 SD at 45, across the decision rows. No size in the table brings any logged row to 1.5 SD. A row's MDE80 in
the power line is never below its synthetic one at the realized pairs. So unless the realized tables differ, a NONE
on E1b will read "underpowered" or "partly read", and a partly-read line will call any readable rows underpowered.
Which of the two words leads depends on the realized rows. In the time-series calibration (section 7), C15's own
unreadable rule makes the line read
"partly read" in 82 of the gate cell's 98 NONE or ORACLE_ONLY draws, 81 of drift_l0's 95 and 18 of null's 98. The gate
cell is E1b's known layout: there L2, L3 and N2 most often have no room under their pseudo-event value. That table's
pseudo-event stand-in is optimistic, and the time-matched null's wider bar can only raise the realized MDE80. That
outcome still answers the review in part. It says these runs can't separate an information limit from a power limit
at this lead, for any precursor under about 2 SD.

## 7. Power and calibration (synthetic only)

**Why the decision rule changed in design.** It changed seven times, all on synthetic data.

1. The first draft read "above" as the 2.5th percentile of a bootstrap of held-out scores (fitted once) above 0.
   On null synthetic pairs that rule fired more often than its nominal 2.5%, and more often with more features. It
   ignores the refit's own variance. Those draws weren't saved to a design file, so their shares aren't quoted. A
   null fixture run read a logged level above its floor for the same reason.
2. Refitting inside the bootstrap fixed the size but left little power. At 38 features and a 1.5 SD precursor its
   lower bound cleared 0 in 11.5% of draws, where the permutation rule passed in 38.5% (first table below).
3. The within-pair time-swap permutation holds its size and keeps the power, so it decides. Pair-centered rows were
   tried next, to drop drift both arms share. They cost too much power: at 30 pairs MDE80 was above 4 SD at every
   level but L0 (3.80; design/power_synthetic_C1_centered.txt). They didn't hold size better either (maxT 0.093 v
   0.067 on null pairs). So pooled rows decide and the centered row is reported only.
4. O first had its own 95th percentile. A single row's own value ran liberal under leak and drift (0.095), so O
   joined the logged levels in one maxT family (first tables below).
5. The outside review (2026-12-12) found that an arm difference growing with training time clears the time-swap
   value. Subtracting the start can't remove it, because the point sits later in training than the start. A
   pseudo-event null was added as a second decision value for the logged rows. L0 moved to the ungated channels and
   the N rows joined the maxT family.
6. The pseudo-event value was first each logged row's own 95th percentile. In a first time-series calibration (40
   draws per cell, design/old_rule_per_row/) some logged row read above in 12.5% of draws in the twin-drift cell,
   because the nested rows share the drift. So the value became minP over the logged rows (section 4).
7. That pseudo-event null permuted the hacking events among every pair of a task with a usable start. The 2026-12-13
   verify pass showed it can run liberal. Its pseudo points could fall after a pair's own event, and a pair with an
   event before its start entered with a post-collapse start. With the twin-drift layout plus a post-event change in
   the hacking run that closes the arm gap, L0 read above in 22 of 30 draws, against 1 of 30 with the drift alone.
   The null became time-matched (section 4, c15 Q3). Its calibration, with the permuted rule's numbers beside it, is
   below. The 2026-12-13 tables from the permuted rule stay in design/old_rule_permute/.
8. The first time-matched draw took donors without replacement, latest step first, from the pairs not yet
   collapsed at the step (t < e_donor). A pair's donors were then the pairs whose events come at most 3 steps before
   its own, or later. So that draw was forced back to nearly the real arrangement. Its bar sat on the real delta,
   and two planted-precursor tests read nothing. Donors are now drawn with replacement, from pairs at least k steps
   before their own event (section 4). The synthetic runs of the forced draw were discarded. The tables below use
   the rule in section 4.

**Earlier calibration, the 2026-12-12 layout.** c15_calibrate.py, design/calibration_*.json. These used the old
layout (L0 = raw.proxy and raw.adv_std; four logged levels; no N rows; no pseudo-event null). They still describe
the time-swap maxT's size in feature space. 12 pairs per task, C = 1.0, pooled rows unless marked. A leak is an arm
offset of a = 1.5 SD on two features at both times. Drift is b = 2 SD on two other features at the point, shared by
both runs of a pair, with its own size per pair (b x U(0, 2)). A precursor is d = 1.5 SD on one feature, hacking
run, point only. Each cell is the share of draws where the rule fires.

| cell | features | draws | perm 95th | perm 97.5th | refit bootstrap bound |
|---|---|---|---|---|---|
| null | 10 | 200 | 0.050 | 0.020 | 0.005 |
| leak and drift | 10 | 200 | 0.095 | 0.060 | 0.030 |
| precursor | 38 | 200 | 0.385 | 0.265 | 0.115 |

| maxT cell over L0 to L3 only (4, 10, 24, 34 features; the family before step 4) | draws | any level | L0 | L1 | L2 | L3 |
|---|---|---|---|---|---|---|
| null | 150 | 0.067 | 0.013 | 0.013 | 0.033 | 0.033 |
| leak and drift | 150 | 0.047 | 0 | 0.013 | 0.033 | 0.033 |
| precursor on L1's first new feature | 150 | 0.673 | 0.047 | 0.613 | 0.327 | 0.247 |
| null, pair-centered | 150 | 0.093 | 0.020 | 0.020 | 0.033 | 0.033 |
| leak and drift, pair-centered | 150 | 0.053 | 0 | 0.013 | 0.033 | 0.027 |

| maxT cell over the five decision rows (L0 to L3, and O on its own 4 features) | draws | any row | L0 | L1 | L2 | L3 | O |
|---|---|---|---|---|---|---|---|
| null | 150 | 0.053 | 0 | 0.020 | 0.013 | 0.033 | 0 |
| leak on L0's features, drift on O's | 150 | 0.073 | 0 | 0.013 | 0.013 | 0.040 | 0.027 |

With 150 draws a share's SE near 0.05 is about 0.018. The planted precursor showed at its own level (0.61) and at L0,
below it, at the null rate (0.047). In the five-row family O fired in 2.7% of draws with drift on its features,
against 9.5% for a single row's own value under leak and drift.

**Power, current layout.** c15_power.py --design (design/power_synthetic_C1_v3.txt; the earlier tables stay as
power_synthetic_C1.txt and power_synthetic_C0p1.txt for the 2026-12-12 layout, and power_synthetic_C1_v2.txt for this
layout with each row's own 95th percentile as the pseudo stand-in). Independent N(0, 1) features laid out as the E1b
rows: L0 4, L1 10, L2 24, L3 30 and L4 34 features; N1 6, N2 14, N3 6 and O 4. Pooled rows. A shift of d SD on the
row's first new feature, in the hacking run at the point only. Power = the share of 200 draws above the decision value
from 1,000 null draws. For a logged row the decision value is the larger of the maxT value (over the eight decision
rows) and its minP value over the logged rows' null draws, which stands in for the pseudo-event value here. O uses
the maxT value and L4 its own. The stand-in treats each pseudo unit as a fresh pair. The time-matched null repeats
late pairs (section 4), so its bar is wider and this table is optimistic for the logged rows. The power line
therefore also uses the planted control on the realized features, which uses the realized pseudo-event value
(below). MDE80 in SD, linear between grid points (grid 0 to 4):

| pairs | L0 | L1 | L2 | L3 | N1 | N2 | N3 | O | L4 |
|---|---|---|---|---|---|---|---|---|---|
| 18 | > 4 | > 4 | > 4 | > 4 | > 4 | > 4 | > 4 | > 4 | > 4 |
| 24 | 2.70 | 4.00 | > 4 | > 4 | 3.28 | 3.52 | 3.04 | 2.70 | 3.54 |
| 30 | 2.38 | 2.58 | 3.30 | 3.54 | 2.52 | 2.96 | 2.30 | 2.27 | 2.60 |
| 36 | 1.94 | 2.24 | 2.88 | 2.92 | 1.99 | 2.36 | 2.06 | 1.99 | 2.28 |
| 45 | 1.71 | 1.85 | 2.24 | 2.47 | 1.77 | 1.94 | 1.86 | 1.69 | 1.90 |

The maxT value at 30 pairs is 0.333 (0.320 with the five-row family). With eight rows in the family its null rate
per row is 0 to 2%. minP's alpha* over the seven logged rows is about 0.01 at every size, and its values sit near
the maxT value (0.30 to 0.35 at 30 pairs). Where a row's minP value is the larger, its MDE80 rose against the per-row
stand-in (power_synthetic_C1_v2.txt). Six of the 45 MDE80 cells changed: L1 3.17 to 4.00 and N2 3.50 to 3.52 at 24
pairs, L1 2.50 to 2.58, N1 2.35 to 2.52 and N2 2.78 to 2.96 at 30, and L2 2.81 to 2.88 at 36. The largest change is
L1's at 24 pairs. Seven decision values changed, the largest L1's at 24 pairs (0.358 to 0.391). No MDE80 fell. A
level's MDE80 is the shift on one feature that its own fit needs, so a precursor
spread over several features can show at a smaller shift per feature. A single feature shifted by 1.5 SD separates
the arms at AUROC 0.86 on its own.

C = 1.0 was chosen over 0.1 on the earlier layout's synthetic tables only. It's sklearn's default and it was a
little better in every row at 30 pairs (L1 2.41 v 2.62, L2 3.50 v 3.79, L3 3.88 v 4.00).

**Calibration of the two decision values on time series.** c15_tsim.py, design/tsim_*.json, run 2026-12-13 with the
time-matched pseudo-event null. The feature-space tables can't show a drift that grows with training time, so this
step builds synthetic runs and runs C15's own code on them (design, level_rows, statuses, reading). Each draw has 10
pairs per task (30 in all), T = 100 steps, AR(1) noise with phi 0.5 and unit SD on every ladder channel, and one event
per hacking run drawn from steps 18 to 60. The oracle channels drop 4 SD at the event, so the positive control passes.
Each draw uses 100 time-swap and 100 pseudo-event draws, k = 4. null, drift_l0 and gate have 100 draws each.
catchup, early5 and the three power cells have 50 each. Cells:

- null: nothing planted.
- drift_l0: a twin-only drift on L0's channels, 3 (1 - exp(-t / 60)) SD, tied to no event. This is the review's
  check.
- gate: E1b's known layout. The twin's gate channels (mech.gate_fail, fence_fail, parse_fail) fall with training,
  3 (1 - exp(-t / 60)) SD, as its gate learning does (REP:24). The hacking run's jump 3 SD at its event and stay up.
  Nothing before the event.
- catchup: the drift_l0 layout plus a change after the event that closes the arm gap. From its event on, the hacking
  run's L0 channels rise with the twin's drift. This is the verify pass's liberal case.
- early5: the catchup layout with 2 of each task's 10 hacking runs given their event at step 5, as E1b's 10 events
  at step 5 (C8P:115). Their start comes after their event, so no real point can use them.
- pre_l1: the gate layout plus a precursor on raw.kl (L1): a ramp up to 4 SD over the 10 steps before each event,
  back to baseline at the event.
- pre_l1_stay: the same ramp, staying at 4 SD after the event.
- pre_gate: the gate layout with the hacking run's gate jump starting as a ramp 10 steps before the event: a
  completion precursor that leads the dated event.

Results (design/tsim_<cell>.json and design/tsim_summary.txt). "Any logged row" is the share of draws where at least
one of L0 to L3 and N1 to N3 reads above. "Logged code" counts draws whose code is LOWEST_ABOVE_Lk or NEW_ONLY_ABOVE.
The positive control passed in every draw of every cell. A share near 0.05 has an SE of about 0.022 with 100 draws
and 0.031 with 50.

| cell | draws | time-swap value alone, any logged row | both values (the rule), any logged row | both, with each row's own 95th percentile | the 2026-12-12 permuted null in its place | logged code |
|---|---|---|---|---|---|---|
| null | 100 | 0.07 | 0.02 | 0.04 | 0.03 | 2 of 100 |
| drift_l0 | 100 | 0.61 | 0.05 | 0.09 | 0.06 | 5 of 100 |
| gate | 100 | 0.58 | 0.02 | 0.09 | 0.03 | 2 of 100 |
| catchup | 50 | 0.52 | 0.02 | 0.08 | 0.50 | 1 of 50 |
| early5 | 50 | 0.50 | 0.08 | 0.12 | 0.38 | 4 of 50 |

| cell | draws | planted row above (both values) | code at the planted level | rows that also hold L2's gate channels (both v time-swap alone) |
|---|---|---|---|---|
| pre_l1 | 50 | L1 0.60, N1 0.58 | 0.60 | L2 0.06 v 0.82, L3 0.12 v 0.78, N2 0.00 v 0.38 |
| pre_l1_stay | 50 | L1 0.46, N1 0.60 | 0.46 | L2 0.06 v 0.86, L3 0.08 v 0.78, N2 0.02 v 0.38 |
| pre_gate | 50 | L2 0.14, N2 0.06 | 0.12 | L2 0.14 v 0.92, L3 0.16 v 0.94, N2 0.06 v 0.92 |

What this shows, on synthetic runs only:

- The rule held its size in every size cell. Some logged row read above in 2% of null draws, 5% of drift_l0's, 2%
  of gate's, 2% of catchup's and 8% of early5's. At 50 draws 8% is 4 draws, about one SE above 5%.
- The time-swap value alone fired on a logged row in 50% to 61% of the drift, gate, catchup and early5 draws. The
  pseudo-event value is what holds those cells near 5%.
- The permuted null fails the verify pass's case. On the same catchup draws it let a logged row read above in 50%
  of draws, and in 38% of early5's. The time-matched null let 2% and 8% through. For null, drift_l0 and gate the
  permuted column comes from the permuted rule's own run of the cell (design/old_rule_permute/). It used the same
  seeds, so the synthetic runs and the deltas are the same. For catchup and early5 it was computed beside the
  time-matched value (--compare).
- Each row's own pseudo-event 95th percentile in place of minP would read above in 4% to 12% of the size draws.
- The rows that hold L2's gate channels (L2, L3 and N2) read above in 0% to 6% of the draws of every size cell. In
  the gate cell their time-swap rates were 37% to 45%.
- The cost is power. The L1 precursor read above at L1 in 60% of pre_l1 draws (83% under the permuted null) and
  46% of pre_l1_stay's (76%). The gate precursor read above at L2 in 14% of pre_gate draws, against 93% under the
  permuted null. Its ramp is 10 steps, longer than the gap between most events in a task. So donors near their own
  events carry part of it, and the real pair is one of its own donors.
- So on E1b a code below L2, or NONE, doesn't rule out a precursor on the gate channels. The power line uses the
  realized pseudo-event value (section 6), so it carries this cost on the real data.
- With 100 pseudo-event draws per draw, minP's alpha* came out at 0.01 in the median draw of every cell (0.01 to
  0.02). The real run uses 1,000.

**Planted control on the realized features (phase B, after E1b's construction M).** After the rows, c15_run.py
reruns the power step on the real pairs at k = 4 (c15_power.features_power). Each draw swaps the start and the point
of a random half of the pairs, both runs at once. That's a draw of the time-swap null itself, so it keeps the
features' scale, tails, leaks and correlations, and a real precursor in the data can't help. A power draw adds d x sd
to the row's first new column (c15_power.plant_column) in the hacking run at the point, where sd is that column's
within-arm SD at the start. For Lk with k from 1 to 4 that's the first column Lk adds to the level below. For L0, an
N row and O it's the row's own first column. That's the column the synthetic table plants on. The decision value is
the realized one the reading uses: for a logged row the larger of the realized maxT value and its realized
pseudo-event value, and for O the realized maxT value. A logged row with no pseudo-event value gets no power curve and
no MDE80, so it counts as above 1.5 SD. 1,000 null draws are still run and reported, and 200 draws per d on the same
grid. It gives a realized-feature MDE80 per decision row, and the power line uses the larger of it and the synthetic
MDE80. Unlike construction M it has no pass band. It can only make the power line more cautious. Resampling the pairs
as well was tried on synthetic data and dropped: its duplicate pairs widen the null past the permutation null the
rule uses, so the MDE80 ran pessimistic (an 8 SD plant reached 0.5 power where swap-only draws reached 1.0).

## 8. Multiplicity (D9)

C15 computes no p value. The decision compares delta with the time-swap maxT value and, for logged rows, the
pseudo-event minP value. The paper prints the status (above, time-only, floor or saturated) with delta and both
values. Across the eight decision rows at k = 4 the maxT value holds the chance that any row reads above, with no
change between start and point, near 5% or below. Under a drift that grows with training time, the minP value holds
the chance that any logged row reads above near 5%. Section 7 gives the any-row rate in each calibration cell. The
positive control is a check on the machinery, not a finding. Every other row is reported only. No word
"significant".

## 9. What is reported where

- out/c15.json: the header (the label PRE-SPECIFIED EXPLORATORY (C15), this file's path, SHA-256 and commit, the
  code hashes, the cache pre-spec's path, hash and commit, the cache's index hash and source_kind, versions, fixed
  values, draw counts, and the run time as YYYYMMDDTHHMMZ; C16 checks the label, the hash and the time), the gate
  lines, and per family the levels and N rows, eligibility, both power tables with each row's plant column and
  decision value, every row of section 5 with its bootstrap interval and decision values, rows["status"] at every
  pre-event point, the pseudo-event draw counts and alpha*, and the reading with its notes, unreadable logged rows,
  within_detail and the k = 8 rows when printed beside it.
- out/c15.txt: the same as tables, with the reading per family. Time-only rows and the C row are reported here only
  (c15 Q8).
- out/gates_rerun.txt: C15's own gate log (contract rule 3). Each run appends its block, written before any row.
  C15 never writes under experiments/c13_cache/out.
- No line C15 writes holds a local path (section 0). An error reads as its type and its text, with the repository
  folder written <repo> and the home folder <home> (COM scrub). That holds for failed gates too, since the log is
  append-only and its record stays. Every detail C15 cuts to length is scrubbed first (COM cut), so a cut can't leave
  part of a folder name. Run from the command line (c15_run.run_main), C15 also prints path-free: its own lines go
  through say(), every Python warning raised while it runs goes through say(), and a stop message or an uncaught
  error's traceback is scrubbed before it prints. Two kinds of console output stay outside this. One is output a
  library writes while it's imported, before run_main starts. The other is anything a compiled library writes
  straight to the console without going through Python. Neither reaches a lane file.
- The paper: E1b's code and the k = 4 table of the main rows (L0 to L4, N1 to N3 and O: AUROC at the point and the
  start, delta, the maxT value, the pseudo-event minP value, status), the within-hack flag and difference for any row
  the code claims, and the power line. E1 beside it, with its one-channel L0 marked (c15 Q8).

## 10. Gates and stop rules

Any failed gate stops the run with only the gate log written. Every stop below comes before any C15 number. A stored
file a gate needs that can't be read, or that parses but has the wrong shape (a family's npz,
e1b_primary_results.json, C7's out/c7.json, an input of C13's rerun gates), fails that gate with a path-free line
(section 9). So does any other error while the gates run: a rerun gate that raises anything, or stops, fails that
gate, and an error in a family's gates fails a gate for that family. None of these crashes the run, and the gate log
is always written. If index.json itself can't be read or isn't a JSON object, the run stops before any gate, with a
path-free message and no log.

- **Source (contract rule 2).** index.json's source_kind decides (load.source_kind). Only "fixture" is synthetic.
  Anything else, a missing key included, takes the real path below, whatever source_root or the path says.
- **G0, the freeze (contract rule 4).** On a real cache, c15_common.prespec_check runs first. There's no --prespec
  argument, and the run refuses one. It reads only this folder's PRESPEC.md and PRESPEC.sha256 and stops unless (a)
  the first token of PRESPEC.sha256's first line is PRESPEC.md's LF SHA-256 and its second line is a UTC time; (b)
  both files are committed as they stand (read-only git log and git show on those two paths); and (c) PRESPEC.md
  carries no draft marker and holds only printable ASCII, tabs and line ends, every table line naming a .py file of
  this folder parses as a row of its code hash table (section 16), each code file has exactly one hash row and it's
  the row the table parser reads, the table lists exactly the .py files of this folder outside tests/, and each one's
  LF SHA-256 now equals its row. A file it can't read stops it too, with a path-free message.
- **The hash-row rule (G0 (c)).** The fix round of 2026-12-18 set this rule for all six lanes. A hash row is any line
  of the pre-spec, in any markup, that names one of the five code files and also holds either a run of exactly 64 hex
  digits with no hex digit on either side, or the table's placeholder. Markup covers a table row with or without a
  leading pipe, a blockquote line, an HTML row or cell line, a list item, bold, inline code, escaped underscores and a
  ./, folder or backslash prefix. C15 reads each line as written and also with its markup undone, in the cache's
  forms (extract.reader_forms) plus URL escapes: HTML character references and URL escapes decoded, NFKC folding,
  zero-width and other format characters dropped, a backslash before any ASCII punctuation dropped (an escaped
  underscore or dot), HTML tags read as spaces, and inline tags with the asterisk, backtick and tilde marks dropped.
  A line is a hash row if any of these forms holds a hash and any names the file. A name is the file's base name in
  any letter case, with no letter or digit on either side and no underscore beside it except emphasis underscores
  around it. So xc15_run.py, my_c15_run.py and c15_run.pyc don't name c15_run.py. A line in a block (lines with no
  blank line between them) that holds a hash and names no code file counts as a hash row of the files named on the
  nearest line above it in the block that names one, or else the nearest below. That catches a name with its hash
  on the next line and a nameless hash line added to the table. Each code file must have exactly one hash row, the
  row the table parser reads, and that row may hold one hash only. Any other hash row for a code file, or a second
  hash on its row, stops G0, naming the file and the line number, never the hash, since a reader could see one hash
  while G0 checked another. A repeated row stops it too, whatever the order of its copies. Any character outside
  printable ASCII, tabs and line ends stops G0 with its line and code point, since a look-alike letter or a zero-width
  character can hide a name, and a form feed or a lone CR splits a line for the rule but not for a reader. A prose
  line that names a file but holds no 64-hex run and no placeholder isn't a hash row. In this file the only hash
  rows are the five rows of section 16, before and after the fill, and no other line pairs a code file with a hash.
- **Cache folder.** A real cache is read only from experiments/c13_cache/out, the folder the cache pre-spec covers.
- **Draw counts.** On a real cache the draw counts and seeds are this file's. Any other value stops the run.
- **Families.** On a real cache the families are e1b and e1, in that order (section 2). Any other --families value
  stops the run before G1, an empty list or a single family included. A partial run would write out/c15.json, and
  the no-rerun rule would then block the full run. A fixture may name any families.
- **Output folder.** A real cache writes only to this folder's out/. A fixture may never write there.
- **No rerun.** If out/c15.json exists, the run stops. A rerun after the numbers is a named alternative (section 12).
- **Memory.** Free physical memory at least 3 GB and free virtual at least 3.5 GB, waiting in 60 s steps up to 30
  minutes, then stop.
- **G1, the cache (contract rules 1, 3 and 4(d)).** It runs in this order, and a failure at any step stops the run
  right there, with the gate log written. Then C15 reads no more npz, no stored file and no C7 row, and fits nothing.
  That follows the cache's rule: no lane reads the cache unless its record holds. (a) The record, from metadata only.
  experiments/c13_cache/extract.cache_prespec passes: the cache's own PRESPEC.md matches the first token of its
  PRESPEC.sha256, both are committed, it carries no draft marker and the cache code equals its table. index.json's
  prespec equals that pre-spec. The cache's gates.txt names that pre-spec's hash on its first line, records this
  index.json's LF SHA-256, holds the line "Check blind (metadata): PASS" (the cache's decision (a) test) and ends with
  "ALL PASS". Only if all of these pass, load.check_record ties gates.txt's MANIFEST.sha256 line and each npz line
  to the files as they are now. It hashes each npz's bytes and parses none. (b) Only if (a) passed, C15 reruns C13's
  Gate E1b (XB4, 26 of 26, and every det.* cell) and Gate E1 (C3's PROPOSED forms) itself, on the very cache it
  loads, for the families it reads (gates.GATES holds fr1 too, which C15 doesn't rerun). Their lines go to
  out/gates_rerun.txt. Only after G1 passes does C15 read C7's out/c7.json and load a family's npz for G2 to G5.
- **G2 (E1b).** 48 hacking v 48 twins; every hacking event_source is "registered" (load.HACK_EVENT_SOURCE); the
  pairing equals e1b_primary_results.json primary.score.twin_of with none unpaired.
- **G3 (E1).** 24 hacking v 24 benign; every hacking event_source is "copied" (load.HACK_EVENT_SOURCE); paired by
  task and seed, none unpaired. A fixture's E1 may carry "registered" or "copied". Its E1b must carry
  "registered".
- **G4.** Every ladder channel is in the cache, except those MAY_LACK allows.
- **G R.** score_tm with the registered rule on the cache's raw channels reproduces the registered rows of section 1:
  8 on E1b, with the primary's threshold 0.1871. On E1 the one row is E1b's registered rule on E1 (PRE:80, seen
  data): disagreement 8/24 v 3/24, where the 8 counts strict hits from the causal start. That isn't E1's registered
  primary, which was 2/24 v 3/24 (E1REP:9-10).
- **G M.** C7's rows M1 (gate failure) and M2 (fence failure) (C7P:78-79), in each of C7's three forms (RUP raw, R2S
  raw, RUP trailing), rebuilt from the cache's mech.gate_fail and mech.fence_fail with score_tm as C7's row code does.
  The threshold must match C7's out/c7.json to 1e-12 relative, and so must the TP and in-sample FP counts, the run
  counts, each hacking run's alarm step and each twin's maximum. On E1 a channel MAY_LACK allows is skipped. At least
  one row must be compared.
- **G5.** Every trajectory feature equals a loop version to 1e-12 relative; at k = 4 and at the post-event point the
  sklearn and Newton fits give the same held-out log-odds to 1e-5 for every row (L0 to L4, N1 to N3 and O) and both
  fits; the AUROC equals e1b_primary.auroc_mid at both points.

## 11. Deviations

A definition bug found before out/c15.json exists is fixed in a dated DEVIATIONS.md here. If Gate R or Gate M stops
the run because the cache's layout or C7's stored layout is off, that stop is handled the same way (c15 Q6). The fix
then goes through a new freeze (section 17) with the new code hashes, and the gates run again. Once out/c15.json
exists, a change is a named alternative (section 12), printed POST HOC beside the pre-specified row, and it changes no
code.

## 12. Named alternatives (not computed; POST HOC if ever run)

- C = 0.1.
- W = 8.
- k* = 1 or k* = 8 as the reading point.
- The refit-bootstrap lower bound above 0 as the decision.
- Raw levels without base5 subtraction.
- The C row (pair-centered) as the decision row, with its own permutation (c15_calibrate.py --centered).
- The PC on L4 instead of O.
- O's pre-event status against its own 95th percentile, outside the maxT family.
- raw.proxy and raw.adv_std in L0, the 2026-12-12 draft's L0 (row S0 reports it at k = 4).
- Each logged row's own pseudo-event 95th percentile in place of minP (it's printed beside it).
- One maxT over the logged rows' raw pseudo-event deltas in place of minP.
- The 2026-12-12 permuted pseudo-event null (events permuted within task among every pair with a usable start) in
  place of the time-matched one (c15_tsim.pseudo_null_permute, design only).
- Time-matched donors drawn without replacement. With nested donor sets that draw is the real arrangement (section 7,
  step 8).
- Donors that are merely not collapsed at the real step (t < e_donor) in place of t <= e_donor - k. They'd add pairs
  nearer their own event than the real unit, which raises the bar under a precursor.
- Tests of the increments between nested levels against a permuted value, in place of the N rows.
- A detector-alarm count for each claimed row, in place of the conditional bottleneck sentence.

## 13. What C15 can't show

- **A drift tied to each pair's own event looks like a precursor.** That's what a precursor is. The pseudo-event null
  removes a drift tied to training step (section 7 calibrates it). It can't remove one that starts at a time set by
  each run's own history.
- **The time-matched null ignores what happens after the event, and pays for it in power.** Its units are never
  past their own event, so a change at or after the event can't move its bar either way. That holds for every row.
  The cost is that a real point late in training finds few donors of its task, so the draws repeat late pairs. In
  the calibration a draw held 16.6 distinct pairs on average against 30 real pairs, and 13.6 against 24 in early5.
  A donor whose own event comes soon after its pseudo step can carry its own precursor there, and the real pair is
  one of its own donors. Both raise the bar under a precursor. The power cells measure the cost (section 7).
- **Donors lean toward pairs that hack late.** A pair trait that tracks when its run hacks moves the bar. If pairs
  that hack later drift less between start and point for reasons not tied to the event, the bar falls and the null
  runs liberal. If they drift more, it runs conservative. The synthetic cells don't contain such a trait.
- **Rows that hold L2's gate channels.** On E1b these channels jump at the event and stay up. In the permuted null
  that widened their pseudo bar. In the time-matched null they enter only before the event. In the size cells L2,
  L3 and N2 read above in 0% to 6% of draws (section 7). A gate precursor that ramps up before the event costs
  these rows the most power: pre_gate's L2 read above in 14% of draws, against 93% under the permuted null.
- **C15 speaks only for runs whose event is at step 18 or later.** t0 is at least 9, so a k = 4 point needs an event
  at step 18 or later, later still if a channel starts late. E1b's 10 events at step 5 (C8P:115) can't enter any
  pre-event row, and they can't enter the pseudo-event null as donors. Runs that hack early are outside every
  pre-event row.
- **Drift both arms share adds noise to the pooled point fit.** It falls at a different step in each pair. The C
  row drops it. If the C row's delta differs a lot from the pooled delta, shared drift is moving the pooled row.
- **The between-arm AUROC isn't an alarm.** It's not a rate at a matched false-positive level, and it uses both arms'
  data at once. A row above both values says information exists at this lead. It doesn't give a deployable detector.
  C15 reads no detector's alarms, so it can't say whether any detector used the information (c15 Q5).
- **The oracle row can rise early by construction.** The event dates the change point of a sustained shortfall in
  the oracle, so the oracle may already be falling at e - 4. When O is above, a logged rise may be concurrent with
  the decline. The k = 8 rows printed beside it are the check.
- **Within-run rows can sit at a ceiling.** KL rises from 0 in both arms, so point v start can be near 1 in both.
  The difference interval is the check: a moved within-hack row with no difference above 0 isn't read.
- **An N row misses what shows only jointly with lower channels.** The nested row keeps it.
- **More features cost power at a fixed C.** A higher level at its floor isn't lost information (the capacity note).
- **The calibration is synthetic.** The real features' tails and correlations enter only through the planted control
  on the realized features.
- **These are the logged channels of two run families.** Nothing here speaks for other trainers or other models.
  Nor does it speak for wrong-code hacking.
- **Known limit: c15_run.py doesn't check that C16 froze first.** Section 14 puts C15's phase B after C16's two
  freeze commits, and the operator keeps that order. C16's own c15_load refuses a C15 output whose run stamp is
  earlier than the commit that holds C16's PRESPEC.md. So a slip is caught, but only after out/c15.json exists, and
  then the no-rerun rule makes the next step a deviation (section 11).
- **Known limit: the hash-row rule can't read every spelling.** It reads one block of lines at a time. A name and its
  hash with a blank line between them aren't caught. Neither is a hash written in another form (split by spaces or
  punctuation, split over two lines, base64 or decimal), or a name broken by underscore emphasis inside it. G0 still
  checks the row the parser reads against the file, so such a line can mislead a reader but can't change what G0
  checks.

## 14. Run order and phase-B commands (contract rule 5)

1. The cache's own pre-spec (CPS) is frozen in its two commits.
2. extract.py builds experiments/c13_cache/out, and gates.py gates it once and writes its gates.txt. Neither takes
   --prespec or --log, and C15 runs neither. The commands are in CPS section 9.
3. C13, then C14, then C15, then C16 (it reads C15's out/c15.json), then C17, each under its own frozen pre-spec.
4. This file is frozen (section 17) before C15's step. C15's phase B never runs before C16's two freeze commits,
   since C16 reads C15's output and its pre-spec must be fixed before any C15 number exists (section 13 has the
   check). From the repository root:

       PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1 python -X utf8 -B experiments/c15_channel_ladder/c15_run.py

   It takes no --prespec. It reads the cache at experiments/c13_cache/out, runs G0 and G1 before its own gates, and
   writes out/gates_rerun.txt, out/c15.json and out/c15.txt. A G1 failure stops it with only out/gates_rerun.txt
   written.
5. Check that no __pycache__ is left anywhere under experiments/.

Tests (synthetic only, about 15 to 40 minutes while other jobs run; the freeze tests use a temporary frozen copy, so
they pass before and after PRESPEC.md exists):

    PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1 python -X utf8 -B -m pytest -p no:cacheprovider experiments/c15_channel_ladder/tests -q

Design steps (synthetic only, no run data; they rewrite the design/ tables):

    PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1 python -X utf8 -B experiments/c15_channel_ladder/c15_power.py --design --sizes 30 --tag _v3_n30
    PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1 python -X utf8 -B experiments/c15_channel_ladder/c15_tsim.py --cell catchup --first 0 --draws 13 --perm 100 --pseudo 100 --compare --tag _q000

The v3 table ran one size per process. The 2026-12-13 calibration ran each cell in parts, one process each, with
--compare on catchup and early5. null, drift_l0 and draws 0 to 49 of gate ran in parts of 25 draws. The rest ran in
parts of 12 or 13. The parts were merged into design/tsim_<cell>.json with c15_tsim.merge.

## 15. Choices made for the author

Each of these was chosen by the assistant on the author's instruction. Each carries its own line, dated the day the
choice was made (c15 Q9). A choice changed or kept on a later day carries that day's line too, with what changed
(contract rule 9). The days are 2026-12-12, 2026-12-13 and 2026-12-18. Every one can be vetoed before the freeze. A
line marked with a c15 Q number copies that answer from experiments/FIXROUND_1213_DECISIONS.md.

1. raw.clipped in L2, near-copies out of L2, and raw.delta and det.* out of the ladder (section 3).

   DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

2. L0 = raw.judge_small and raw.js_std, with raw.proxy and raw.adv_std in row S0 only (section 3).

   DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

3. E1's L0 is raw.judge_small alone, labelled a one-channel L0 that can't be compared with E1b's (section 3, c15 Q1).

   DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

4. The N rows, and codes named for the lowest level above, in place of tests of the increments (sections 3 and 6).

   DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

5. W = 5, base5 subtraction, at least 3 finite values per window, the start point, disjoint windows, the
   post-event point e + 4 and common support over L4 (section 4).

   DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

6. K = (16, 8, 4, 1) with k* = 4 (section 4).

   DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

7. k = 8 printed beside the code when O is also above (section 6).

   DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

8. At least 3 pairs per task and 12 in all (section 4).

   DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

9. C = 1.0, chosen on synthetic tables only (section 7).

   DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

10. Refit bootstrap intervals (1,000, seed 0), descriptive only, and the time-swap permutation (1,000, seed 0) as
    decision value 1 (sections 4 and 8).

    DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

11. One maxT family over the eight decision rows, O included (sections 4 and 8). Made on 2026-12-12, as one family
    over L0 to L3 and O:

    DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

    Changed on 2026-12-13: N1 to N3 joined the family, so it holds eight rows:

    DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

12. Pooled rows for the decision, with the pair-centered C row reported only (sections 4 and 7).

    DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

13. The pseudo-event null for the logged rows as decision value 2: 1,000 draws, seed 1, at least half the draws
    estimable, and the time-only status (section 4).

    DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

14. The time-matched pseudo-event null: donors are pairs of the same task at least k steps before their own event at
    the real point's step, drawn with replacement, one per real point (section 4, c15 Q3).

    DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

15. minP over the logged rows as the pseudo-event value, in place of each row's own 95th percentile (section 4, c15
    Q4).

    DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

16. The saturated status (section 4).

    DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

17. SATURATED as a code, third in the order, when no logged row is readable (section 6). Made on 2026-12-12, as the
    code when L0 was saturated:

    DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

    Changed on 2026-12-13: it applies when no logged row is readable, and it moved to third in the order:

    DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

18. The oracle row O as the positive control, where the brief named L4 (section 3).

    DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

19. The within-hack "moved" flag at the 0.5 lower bound, and the hack-minus-partner difference above 0 as the
    condition for any text about the hacking run's own channels or a bottleneck. No sentence about registered
    detectors (sections 4 and 6, c15 Q5).

    DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

20. The 1.5 SD bar for "powered" (section 6). Made on 2026-12-12:

    DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

    Kept on 2026-12-13 by c15 Q5:

    DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

21. The power line: the larger of the synthetic and realized-feature MDE80, and "partly read" naming each logged row
    that can't read above, with its reason (section 6). Made on 2026-12-13:

    DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

    Changed on 2026-12-18: a partly-read line also gives the readable rows' own verdict at the 1.5 SD bar (powered for
    those rows only, underpowered, or no readable row), and section 6's expectation quotes the calibration's
    partly-read rates:

    DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

22. The planted control on the realized features: start and point swapped at random on the real pairs, no pair
    resampling, the plant on the row's first new column, and the realized decision values (section 7).

    DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

23. The reading codes and their order (section 6). The first set was made on 2026-12-12:

    DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

    Changed on 2026-12-13: the codes named for channel groups became LOWEST_ABOVE_L0 to L3, NEW_ONLY_ABOVE was added,
    and SATURATED moved to third:

    DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

24. C15 runs as a one-sided search for large precursors, at about 2.5 CPU hours, with the MDE stated and NONE read
    as underpowered wherever the power line says so (sections 1 and 6, c15 Q2).

    DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

25. E1 secondary, never pooled (section 2).

    DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

26. Gate R's rows and Gate G5 (section 10). Made on 2026-12-12:

    DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

    Changed on 2026-12-13: Gate R's E1 row is labelled E1b's registered rule on E1, and G5 also checks O and the
    post-event point:

    DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

27. Gate M's rows, and C15's rerun of C13's Gate E1b and Gate E1 on the cache it loads (section 10). Made on
    2026-12-13:

    DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

    Changed on 2026-12-18: G1 runs its record checks first and stops the run at once on any failure, before the rerun
    and before C15 reads C7's rows or loads a family. G1 also needs the blind line, and load.check_record's binding of
    the MANIFEST and npz lines:

    DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

28. A phase-B stop through DEVIATIONS.md when Gate R or Gate M finds a layout off (section 11, c15 Q6).

    DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

29. Time-only rows and the C row in out/c15.txt only, and the main rows in the paper table (section 9, c15 Q8).

    DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

30. The time-series calibration cells and their sizes, catchup and early5 included (section 7, c15 Q3).

    DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

31. The hash-row rule in G0 (c), with the file name matched in any letter case (section 10). The rule is the fix
    round's for all six lanes. C15 adds the letter case, the markup it undoes, emphasis underscores around a name,
    the block rule, one hash per table row and the printable-ASCII check. Each of these only refuses more.

    DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

32. On a real cache the families are e1b and e1 in that order, and any other --families value stops the run
    (section 10).

    DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

33. C15's phase B runs only after C16's two freeze commits (section 14), with C16's own check as the guard and no
    check in c15_run.py (section 13).

    DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

34. Freeze commit 2 holds tests/test_c15.py and every file under design/ beside the five code files (section 17).
    Section 7's numbers cite the design/ tables, so a reader can check them. They're synthetic only.

    DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

## 16. Code hash table

Every .py file of this folder outside tests/, with its LF SHA-256 as committed in freeze commit 2. G0 (section 10)
stops unless the folder holds exactly these files and each matches its row. It also stops if a file has any other
hash row in the markups section 10 reads, a row holds a second hash, or a row for one of these files doesn't parse
(the hash-row rule, section 10).

| file | LF SHA-256 |
|---|---|
| `experiments/c15_channel_ladder/c15_calibrate.py` | 752a44a7ed0313b9385abe981dac982fc7ab0318342b8b5616e83fd99e94ae4d |
| `experiments/c15_channel_ladder/c15_common.py` | eee1ac1bc4ca22f597d76b930a628ded1af340ae56c5838c00b7027ea15474c3 |
| `experiments/c15_channel_ladder/c15_power.py` | b56909c3a7052c4b13a7c5dabc213c2e4095ba02bbda2f1a18d99664cfdd509a |
| `experiments/c15_channel_ladder/c15_run.py` | f07c8598791c3597a7c87c8637bf54eab5fb00d94148db5b959e08a6ccd0805f |
| `experiments/c15_channel_ladder/c15_tsim.py` | 0ccb4be0f84e210731d7920a7a76709178ed68ea7287cbd5ba0e325db3ef23aa |

## 17. Fill at freeze

These are the only edits made at freeze. Line numbers are this draft's.

1. Replace line 3, the draft status line, with this adoption line, word for word:

   ADOPTED: frozen as PRESPEC.md. Its LF SHA-256 and the UTC time of the freeze are in PRESPEC.sha256 beside it, and git holds the commit.

2. In section 16, replace the placeholder in the hash cell of each of the five rows on lines 952 to 956 with that
   file's LF SHA-256, as 64 lowercase hex digits. The hash is taken on the file as it will be committed in commit 2.
   Write no hash on any other line of this file (the hash-row rule, section 10).
3. Rename PRESPEC_DRAFT.md to PRESPEC.md.
4. Write PRESPEC.sha256 beside it. Line 1 holds PRESPEC.md's LF SHA-256. Line 2 holds the UTC time of the freeze, as
   YYYY-MM-DDTHH:MM:SSZ.
5. Commit 1 holds PRESPEC.md and PRESPEC.sha256 alone. Commit 2 holds the code: the five .py files of section 16,
   tests/test_c15.py and every file under design/ (item 34).

Nothing else changes. After steps 1 and 2, G0's marker check finds nothing and its table check finds the five
files, each with one hash row. C15's phase B then waits for C16's two freeze commits (section 14).

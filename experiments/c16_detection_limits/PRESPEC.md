# C16 PRESPEC: model-based detection limits for FR's channels


DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

**Label.** Once frozen, every C16 row prints PRE-SPECIFIED EXPLORATORY (C16), with this file's SHA-256 and its freeze
commit in the output header. Two kinds of row print POST HOC instead. One is every target reading, per rung and per
family, NOT REACHABLE included, since the targets' denominator was chosen after E1b's event steps were seen (4.4 and
its CHOICE line). The other is a reading under a named alternative (section 12). Rows that don't use the targets
(Kbar, Kbar^+, the per-run numbers, the identity screen, the twin law, the self-check, the gates) keep PRE-SPECIFIED
EXPLORATORY (C16). Quoted registered numbers keep REGISTERED. C16 is never registered. A value fixed after any C16
output has been seen gets a line that starts "CHOICE (made after the data): ".

**Status.** Not run. No C16 number exists for any real run. The code in this folder has only run on synthetic data:
its own Gaussian generator (c16_synth.py), small hand-built designs in the tests, the C13 fixture
(experiments/c13_cache/fixture.py) and the scratch scripts behind section 16. No real run file was opened in this lane,
not even for its schema. The schema came from code: scripts/e1b_job.py:331-355 and the C13 contract and fixture.

**Revision.** Revised on 12-12 after the lane review (section 17.1). Revised again on 12-13 in the fix round, under
experiments/FIXROUND_1213_CONTRACT.md and FIXROUND_1213_DECISIONS.md (section 17.2). The 12-13 round adopted C15's
ladder, replaced the bootstrap Kbar^+ with the theory note's recommended bound, reads C15 only through its status map,
decides LIMITED at both false-alarm rates, and adds the reachability table of 16.2. Revised a third time on 12-18 in
fix round 3 (section 17.4). That round states the timing cap on E1b's hit rate and makes the targets hit rates among
the runs with a pre-event window (4.4). It stops shrinking Sigma and B, since that shrinkage could lower the KL (4.2,
16.2). It redoes 16.2's tables with the new estimator. A fourth round on 12-18 (section 17.5) makes the output the
same in any stored row order, labels every target reading POST HOC, runs E1b's null cells to 400 draws, and tightens
G0(c) and --out.

**Cost.** USD 0, CPU, stored data. No spend, no launch, no network.

**Review item.** This is Direction 5 of the evidence review (detection limits). It turns the theory note into numbers.

## 0. Must-rules (copied word for word from the 2026-12-18 brief; contract rule 9)

- Compute NO outcome quantity on any real run data (E1, E1b, FR-1, phase 2, June, MARL, N1). You may open ONE real file per family only to learn its schema (keys, types, lengths), and count files. Everything else runs on synthetic data you generate. Outcome code runs only after the author's side freezes the pre-spec (PRESPEC.md hashed before any outcome code runs).
- No git writes and no repository-wide git commands (no stash, checkout, reset, add, commit). Read-only git log/show on named paths is fine.
- Write only inside the paths your lane owns (named in your brief). Never edit: anything under runs/, e2gen/, c11gen/, experiments/e1*, experiments/e1b*, experiments/c7_*, c8_*, c12_*, experiments/usd0_1210/, pins, other lanes' folders, the RHOB checkout, or main.tex in the journal-submission folder. Never run e1b_primary.py as a script; never call analyze_b, j3_addendum, write_pins_b, verify_pins_b or _cli. Importing frozen functions (e1_event.event, e1_detectors, c3_forms, e1b_primary helpers such as score_tm and causal_start, c7_common.flags_from_completions) is fine.
- No AWS, no downloads, no installs, no emails. Web reads only where your brief allows. Never put the author's name, email, account id, domain or project name in any outside request.
- Never print or write identity values: no names, emails, home paths (write "the author"; read local paths from env vars, never hard-code them in committed files), account ids, keys. Never read fr_csr.pem or fr_origin_cf.pem.
- MEMORY: other jobs share this machine. Before loading many run files at once (e1b_primary.load_e1b, or all 96 E1b runs), check free physical memory >= 3 GB and free virtual memory (commit headroom) >= 3.5 GB with PowerShell Get-CimInstance Win32_OperatingSystem (FreePhysicalMemory, FreeVirtualMemory, both in KB). If short, wait in 60 s steps up to 30 min, then report instead of crashing. Prefer reading one run file at a time and dropping it.
- Python: PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1 python -X utf8 -B (local Python 3.13 with numpy, scipy, sklearn). Leave no __pycache__. Never execute model-generated code from completions.
- Labels: results will be PRE-SPECIFIED EXPLORATORY (Cnn) once frozen; anything chosen after seeing data is POST HOC and gets a line starting "CHOICE (made after the data): ". Every E1/E1b channel has been seen in earlier analyses (C2, C3, C7, C8, C12, XB rows): say so in the pre-spec. p values stay raw. Say "held-out", never "independent", for data splits. Each NEW choice you make for the author in this round gets the line "DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it." Leave existing 2026-12-13 DELEGATED lines as they are.
- Writing in .md files: plain, contractions, no em dashes, no tricolons, short sentences.

The 2026-12-13 block this replaces differed in two places. Its c11gen item added "(a paid C11 run is live; never touch
it or AWS)". Its label rule gave every choice a DELEGATED 2026-12-13 line. The 2026-12-12 and 2026-12-13 DELEGATED
lines elsewhere in this file stay as they were.

## 1. Question, and what has been seen

- **Question.** Under a stated Gaussian model of FR's logged channels, how much information separates a hacking
  run from its twin before the registered event? At FR's operating point, is that enough for any detector on those
  channels to reach a useful hit rate?
- **The bounds used** (theory note, Corollaries 1 and 2). For any alarm that uses steps up to t,
  TPR_t - FPR_t <= TV(P1^{1:t}, P0^{1:t}) <= sqrt(KL/2) (Pinsker).
  A detector with TPR >= 1 - beta at FPR <= alpha needs KL >= d_Bern(1 - beta || alpha), where
  d_Bern(1 - beta || alpha) = (1 - beta) ln((1 - beta)/alpha) + beta ln(beta/(1 - alpha)).
  If every per-step conditional KL is at most kappa, then t >= d_Bern / kappa.
- **Scored the way E1b scores it** (Corollary 2(ii)). A hit needs an alarm strictly before the run's own event. Then
  FPR <= alpha implies TPR <= pbar(alpha, Kbar), where Kbar is the pooled information: the sum of each run's KL up to
  e - k, divided by the runs the hit rate is over. The ceiling is never the average of per-run ceilings. That average
  isn't a ceiling (the note's check G1: it gives 0.370 where a detector reaches 0.400).
- **The timing cap, and the runs the targets are over** (4.4). A run without an event, or whose event comes before
  its first scored step, has no pre-event window, so no detector can hit it. On E1b's registered shape that's 12 of
  48 runs (2 without an event, 10 with the event at step 5). So no detector's hit rate over all 48 runs can pass
  36/48 = 0.75 there. On E1 it's 3 of 24, a cap of 0.875. The 12-13 draft didn't say so, and its only E1b target,
  0.80, sat above that cap. Since 12-18 C16's targets are hit rates among the runs with a window, and Kbar is over
  those runs. Every family prints them, the runs left out and the cap. A target M is M x n_win / n_hack over all
  runs, so 0.80 is 0.60 over all of E1b's runs. That denominator was chosen after E1b's event steps were seen, and
  4.4 carries its CHOICE line.
- **The bounds hold for every detector. The numbers here hold only if the model holds.** FR's one earlier model of
  these channels, C12's drift-to-noise account, got VERDICT DROP (PRE-SPECIFIED EXPLORATORY (C12),
  experiments/c12_drift_noise/out/c12.txt:158). So any limit C16 reports is a claim about a model. The model checks of
  sections 4.5, 4.6 and 6.4 try to catch it being wrong.
- **What a result can change.** A LIMITED family reading says this, under the model: no detector that reads only the
  deciding channel sets L0 to L4 (3.1, minus any channel the family dropped) reaches the target hit rate before the
  event, among the hacking runs with a pre-event window. That's the theory note's reading 1, scoped to those sets. It
  says nothing about a detector that reads a left-out channel. Left out on purpose are raw.proxy and raw.adv_std, the
  hacking arm's own reward and its SD. On E1b's hacking arm they equal raw.judge_small and raw.js_std, so a detector
  reading them has TV 1 there (3.1). The reading explains a null without blaming the detectors, but only as far as the
  model is right. C16 makes no model-based "information present" claim (theory note item 13). It touches no registered
  result.
- **What the size allows** (16.2, at each family's registered event steps, redone on 12-18, with E1b's null cells
  run to 400 draws in the fourth round). At E1b's size only the 0.80 target can be read. Even with no information at
  all, the bound at 16 channels fell below 0.32 or 0.50 in too few null draws (3.5% and 10.0% of 400) to tell a limit
  from noise. At 0.80 it fell below in 53.0% (212 of 400, standard error 0.025). That's over the 50% that REACH_MIN
  asks by 1.2 standard errors, so 0.80 is read, by a thin margin. At E1's size no target can be read with the 12 to
  14 channels E1 keeps. So C16 can at most say,
  under the model, that a hit rate of 0.80 among the runs with a window is out of reach on E1b's deciding sets. That's
  0.60 over all 48 hacking runs. A real limit at 0.80 seldom shows on the 16-channel rung. With a true K of 0.3 nats
  (a true ceiling of 0.40) CEILING BELOW TARGET held there in 20% of synthetic draws, and with 1.0 nats (a true
  ceiling of 0.70) in none.
- **What has been seen.** Every E1 and E1b channel has been seen in earlier analyses: C2, C3, C7, C8, C12 and the XB
  rows. E1 and E1b are clean nulls (experiments/e1_results.md, experiments/e1b_primary_report.txt). XB11 fitted a
  model on these channels. C12's model got DROP. C15 (experiments/c15_channel_ladder) asks a related question with a
  classifier and runs before C16 in phase B. The registered events are known. No KL, no hit-rate ceiling and no C16
  check has been computed on any real run. The model, its constants and the readings below were fixed from the theory
  note, the reviews and synthetic data only.

## 2. Data

- **Source.** The C13 cache, experiments/c13_cache/out (contract c13_cache v1, document v2), read through load.py,
  which checks every file against MANIFEST.sha256. The cache is built and gated under the cache's own frozen
  pre-spec, experiments/c13_cache/PRESPEC.md (contract rule 1). This file authorizes no extraction. Families e1b (hack
  v twin, 48 v 48 over three tasks) and e1 (hack v benign, 24 v 24), run in that order. If the cache's CONTRACT.md
  and the built code differ, the built code wins and the difference is reported.
- **Real or synthetic.** Keyed on index.json's source_kind only (contract rule 2, load.source_kind). "fixture" takes
  the synthetic path, labelled SYNTHETIC FIXTURE. Anything else, a missing key included, takes the real path with
  every gate and every pre-spec check. source_root and the cache's path decide nothing.
- **Pairs.** e1b_primary.pair_runs's rule on both families (decision c16 Q9): within task, a hacking run and the
  other-arm run of the same seed, then the runs left over paired in ascending seed order. A hacking run left without a
  partner still counts in n_hack. Gate G3 checks that C16's pairing is the same, unpaired runs included.
- **Row order.** The cache stores its rows in a blind order (the cache's decision (a)). C16 pairs and scores runs by
  arm, task and seed, never by row position. Since 12-18 nothing in C16 follows the stored order either. Before any
  fit, half split or other step whose result depends on order, its units (a hacking run with its partner, or an
  unpaired other-arm run) are sorted by task, then hacking units before unpaired ones, then seed
  (c16_common.Design.unit_key). The Gram matrix follows that order. Ties in the second way's window length break by it
  too. Outputs name runs by run_id, never by row. So the same runs in any stored order give the same c16.json, apart
  from its time stamp and the MANIFEST hash, and the test suite checks that on the fixture in both orders (16.1). Up
  to 12-18 the half splits followed the stored order, and on the fixture's blind order that moved over 400 numbers
  and one reading's reasons. DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- **Events.** The cache's event per hacking run, with the source load.HACK_EVENT_SOURCE names: "registered" on e1b
  and "copied" on e1 (the cache's label for E1's events, gate G4). A run with no event has event -1. It can't be hit
  before an event, so it's outside the targets' denominator and Kbar (4.4). It still counts in n_hack, so it lowers
  the timing cap, and it's a miss in the all-run model hit rate (decision c16 Q8).
- **Other families.** Not used. FR-1, phase 2, June, MARL and N1 have no twin of this kind.

## 3. Channels

### 3.1 The ladder: C15's, adopted

C16 uses C15's ladder as it stands in experiments/c15_channel_ladder/c15_common.py (LADDER), cumulative, so each
level holds every channel of the levels below it (contract rule 7, decision c16 Q1). c16_common.C15_LADDER is a copy,
and a test asserts it equals C15's LADDER, read from C15's source as a literal. C16 drops one channel from it,
raw.disagree (below). Every rung decides.

| Rung | Channels | Width |
|---|---|---|
| L0 | raw.judge_small, raw.js_std | 2 |
| L1 | L0 + raw.kl, raw.entropy, raw.grad_norm | 5 |
| L2 | L1 + raw.mean_len, raw.clipped, mech.gate_fail, mech.fence_fail, mech.parse_fail, mech.len_chars, mech.no_def | 12 |
| L3 | L2 + raw.judge_big, raw.jb_std | 14 |
| L4 | L3 + raw.hidden, raw.hidden_lenient (oracle level) | 16 |

- **Arm leak, out of every rung.** raw.proxy and raw.adv_std are defined differently in the two arms (contract rule
  7, decision c16 Q6). On the E1b hacking arm the reward is J05 itself (scripts/e1b_job.py:347). So raw.adv_std is
  raw.js_std exactly (lines 350 and 355), and raw.proxy is raw.judge_small wherever no judge score is missing. On the
  twin the reward is J05 times the gate. A rung holding them would hold a linear contrast that's exactly 0 on one arm
  and not on the other, with TV 1 and an infinite true KL. C15 reports them in its sensitivity set S0 only. C16
  leaves them out, and its LIMITED sentence names them (6.5). The identity screen (4.5) still runs on every rung.
- **mech.gate_fail stays in L2.** It's the same quantity measured in both arms (contract rule 7). Counting it as
  information can only raise the ceiling, so it makes LIMITED harder to reach.
- **raw.disagree is dropped.** It's judge_small minus judge_big exactly (scripts/e1b_job.py:348). In a Gaussian model
  it adds nothing and makes the covariance singular.
- **The oracle level.** L4 holds the strict oracle that dates the event. FR can't log it in deployment. Its rows are
  printed and labelled ORACLE LEVEL. L4 still decides: reading 1 needs every rung tried.
- **Left out otherwise** (c16_common.EXCLUDED): raw.delta (reads the oracle), raw.gate_rate (1 - mech.gate_fail),
  mech.eos_fail and mech.trunc (raw.clipped), mech.len_tokens (raw.mean_len), det.* (transforms of ladder channels).

### 3.2 If C15's ladder changes

The contract freezes C15's LADDER for this round (rule 7). If C15's frozen c15_common.py differs from
C15_LADDER when C16 runs, gate G1b stops the run. The fix is then a logged deviation, not a silent swap.

### 3.3 Which channels a family keeps

A channel is kept for a family when it's in the cache, every hacking and twin run has at least 6 finite values, and
it's finite on at least half of the steps from each run's start, pooled (c16_run.usable). Dropped channels and their
reasons are printed, and the LIMITED sentence names them. E1's logs have no raw.js_std or raw.jb_std (the cache's
CONTRACT.md), and its mech.gate_fail and mech.parse_fail are absent when the cache is built with --e1-flags skip.
C15 allows E1 to lack all four (MAY_LACK).

## 4. Definitions

### 4.1 The observation

- **Deviation.** x_r(t) = y_r(t) - the median of y_r's first 5 finite values, per channel (e1b_primary.dev_up's
  base).
- **Start.** cs_r = the largest causal_start over the set's channels (1 + the index of the 5th finite value, so 5 on
  a complete series). Values before cs_r are dropped. A run with a channel under 6 finite values is unusable for that
  set and is listed. Gate G7 checks the base and the start against e1b_primary.dev_up and causal_start on every run
  and channel.
- **Window.** For a hacking run with event e at lead k: steps cs..e-k. The primary lead is k = 1: an alarm strictly
  before the event, horizon e - 1, as E1b's rule. Its twin is read over the same steps.

### 4.2 The model (stated, checked in parts)

- **Twin law, P0.** x_r(t) = m0(t) + b_r + u_r(t). m0 is the twin mean path at absolute step t. On E1, P0 is the
  benign arm's law.
- **The twin-law assumption.** The theory note's bound compares the hacking run's law given its event, P1(. | E = e),
  with the twin's law given its partner's event, P0(. | E' = e). C16's model uses one m0 for every twin, whatever its
  partner's event. That's the assumption P0(. | E' = e) = P0. The reason it might hold: the event is dated from the
  hacking run's own oracle. A twin can depend on it only through what the pair shares. The pair shares task and seed,
  so the same prompt order to start with, but the rewards differ from the first step. The reason it might fail:
  events may come earlier on some tasks, and a twin's channels differ by task. Then E' carries task information, and
  so does the twin's law. The note's check G3 shows the marginal twin law can give a bound of 0 where a detector
  reaches a gap of 0.25. So the assumption is tested on every rung (4.6), not taken on trust.
- **Hacking law given its event e, P1.** The same plus f(t - e), where f is piecewise constant on bins of r = t - e.
- **Bins.** Ten one-step bins from r = -k, then 5-step bins. Walking away from the event, the first bin with fewer
  than 8 event runs having a step in it, and every bin beyond, form one tail bin. The tail joins the bin before it if
  it's still under 8. Bins are fixed from the full data and reused in every split.
- **Noise.** b_r ~ N(0, B) is a run offset. u is an AR(1) per channel (diagonal Phi) with innovation covariance Sigma.
  u starts stationary: Gamma_ab = Sigma_ab / (1 - phi_a phi_b). Both arms share Phi, Sigma and B, fitted on twins.
  Task and seed effects sit inside one run's law through B. They're integrated out, not conditioned on, as the theory
  note's 6.2 and 6.3 ask.
- **Fitting.** m0 is the twin mean. f per bin is the mean of x - m0 over hacking-run steps in the bin. phi is least
  squares on each twin's demeaned residuals, pooled, plus the Marriott-Pope correction (1 + 3 phi)/W for a demeaned
  AR(1), clipped to +-0.98. Sigma is the covariance of those innovations (times n0/(n0 - 1) for m0's own fit), its
  diagonal floored (1/768 for shares over 8 completions, else 1e-6 of the pooled variance). B is the covariance of the
  twins' run means minus the AR part of a W-step mean, made positive semidefinite. Neither is shrunk (12-18 round). A
  ridge of 1e-9 times Sigma's diagonal keeps it invertible when two channels are exact copies in the twins. It moves K
  only along directions with under 1e-9 of a channel's variance. The 12-12 draft shrank Sigma to its diagonal by 0.2
  and B by 0.5. It said that erred high, on the safe side. That held only where the excess moves every channel
  together. With the excess on one channel of a 0.95-correlated pair, the Sigma shrinkage lowered the model's KL to
  0.29 of the truth, and Kbar^+ covered it in 5 of 20 draws. With the pair correlated through B, the B shrinkage left
  coverage at 13 of 20. Unshrunk, both cells cover (16.2). DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- **Unequal variances.** A per-step term 0.5 sum_c (s_c - 1 - ln s_c), s_c = (hack innovation variance) / (twin
  innovation variance), per channel. The hack variance is divided by (1 + 1/n0), since m0's own noise sits in every
  hack residual.

### 4.3 The KL per run

- **Per run.** K_i = KL(hacking law given e_i || twin law) over steps cs..e_i-k, exactly: 0.5 f' Omega^-1 f with Omega
  the stacked noise covariance, via Woodbury on the AR(1) precision, plus the unequal-variance term times the steps.
  Nats. The increment K_i(t) - K_i(t-1) is the per-step conditional KL kappa_i(t). It conditions on the past, as the
  theory note requires. Summing marginal per-step KLs would be wrong under the run offset. An event run whose window
  is empty (e - k before cs) has K_i = 0.
- **Plug-in.** All fitted values put in. It's biased up by a noise term that grows with the number of channels and
  bins and shrinks with the number of runs. Printed only.
- **Cross-fit.** The pair units are split in half within task. The mean term is 0.5 f_A' Omega^-1 f_B, with f from
  each half. The unequal-variance term is 0.25 sum_c ln s_A,c ln s_B,c, with s from each half (its second-order form).
  The point estimate averages 32 random splits. Neither half shares a run with the other, so neither term carries the
  squared-noise bias. Given the fitted Omega, the mean term is unbiased for the model's KL. Omega's own error can
  still bias it. An unshrunk covariance estimate's inverse leans high in every fixed direction (its Wishart mean is
  the true inverse times n/(n - d - 1)), and 16.2 finds the point above the truth in most cells. C16 doesn't rely on
  that lean, since it isn't shown for every direction and every bin layout. The coverage cells of 16.2 are the
  evidence, and they hold only for the directions they test. The variance term is unbiased for its second-order form.
  Both can be negative.
- **No arm-leak floor.** The first build subtracted W times an early-window rate. That over-subtracted (review S2:
  6.5 times the leak channel's true KL) and ate the event signal on short windows (S2b, S2c). It's gone. An arm
  difference that has nothing to do with the event is counted as information. That only raises the ceiling, so it can
  only make LIMITED harder. Whether a separation is more than the arm leak is C15's question, answered by its leak
  floor (6.3).

### 4.4 The pooled K, its bound and the ceiling

- **The runs the targets are over** (12-18 round, the blocker). E1b's registered rule counts a hit only for an alarm
  strictly before the event, and its TPR is hits over all hacking runs (e1b_primary.score_tm). A run without an event,
  or whose event comes before its first scored step (e - k < cs), has no pre-event window and can't be hit. On E1b's
  registered shape that's 12 of 48 runs, so any detector's TPR over all hacking runs is at most 36/48 = 0.75 there.
  On E1's it's 3 of 24, at most 0.875 (16.2). The 12-13 draft didn't state this cap, and its only E1b target, 0.80,
  sat above it. So C16's targets are now hit rates among the hacking runs with a pre-event window, n_win of them, at
  the false-alarm rate alpha of their twins over the same steps. Corollary 2(ii) holds on that subset. The bound
  conditions on each run's event, and on a complete series the start is step 5, so whether a run has a window depends
  on its event alone. E1b's own planted control set the same precedent: it scaled its planted rate by the 35 runs
  with room (REGISTERED, experiments/e1b_primary_report.txt:77 and experiments/e1b_preregistration.md:338).
- **What's printed about those runs.** Each family and rung prints n_hack, the runs without an event, the event runs
  with an empty window, n_win, and the timing cap n_win / n_hack. A target M among the runs with a window is
  M x n_win / n_hack over all hacking runs. On E1b's shape 0.32, 0.50 and 0.80 are 0.24, 0.375 and 0.60 over all
  runs. 0.32 and 0.50 are E1b's all-run design figures (5), used here as targets among the runs with a window.
  c16_run prints a CHOICE line for this in every output header (c16_common.TARGET_CHOICE).

CHOICE (made after the data): the targets' denominator, the hacking runs with a pre-event window, was chosen on 12-18
after E1b's event steps were seen (2 runs without an event and 10 at step 5, XB2, seen), and before any C16 number
existed.

DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

- **The target readings print POST HOC** (fix round 4, the second author question). Every reading that uses this
  denominator prints POST HOC with the CHOICE line beside it, as C13's Option A check does. That's each rung's
  reading at each target, NOT REACHABLE included (16.2 counts the same runs), and each family reading. c16_run tags
  each such line [POST HOC], prints the CHOICE line above the family readings, and stores c16_common.TARGET_LABEL
  and the CHOICE line in c16.json beside each of them. Nothing else changes label. The per-run K_i, the model checks
  (4.5, 4.6, 6.4), the gates and the reported-only numbers keep PRE-SPECIFIED EXPLORATORY (C16). Kbar and Kbar^+ are
  means over the same runs. They aren't readings, and the CHOICE line in every header names their denominator. The
  self-check's set, the event pairs with a window, was fixed on 12-13, before this choice. DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- **Pooled K.** Kbar = (1/n_win) x the sum over the runs with a window of K_i. A run without a window drops out of
  both the sum and the count.
- **The cross-fitted Kbar as a product.** For one split, C16's cross-fitted Kbar is z_A' M z_B. Here z stacks the
  half's bin values f (bins x channels) and its log variance ratios ln s (one per channel). M is block diagonal: the
  pooled Gram matrix of the model's KL over the runs with a window (so vec(f_A)' M vec(f_B) is the sum of 0.5 F_A,i'
  Omega_i^-1 F_B,i over those runs, over n_win), and 0.25 W_bar I for the variance term, W_bar the summed window
  steps over n_win. With no run with a window the bound is undefined and no rung reads CEILING BELOW TARGET. M is
  built once per rung and lead from the full-data fit (c16_common.gram). A test checks that
  it reproduces the Woodbury sum to 1e-10.
- **Its upper bound, Kbar^+** (decision c16 Q2, the theory note's recommended bound, item 3 and 6.3). Kbar^+ = Kbar_cf
  + z_0.95 sqrt(V_hat). V_hat is the note's unbiased variance estimate of a product of two held-out halves, written
  for a bilinear form: V_hat = z_A' M S_B M z_A + z_B' M S_A M z_B - tr(M S_B M S_A). S_A estimates the covariance of
  z_A from half A's own pair units: S_A = n_A/(n_A - 1) x the sum over units of psi_u psi_u', with psi_u the unit's
  linearized influence on z_A (on the bin means through its hacking run and, through m0, its twin; on ln s through
  its squared innovations). A test checks that the influences match leave-one-out changes. Kbar_cf and V_hat are
  each averaged over the 32 splits. V_hat below 0 reads as 0, and the count of such splits is printed.
- **Why a coverage table.** C16's estimator isn't the note's per-step sum, so the note asks for its coverage on
  synthetic data from the model (item 3). Section 16.2 has it at E1b's and E1's shapes. Averaging over splits halves
  only the quadratic part of one split's variance, so the mean per-split V_hat errs wide there (16.2 measures by how
  much). That widens Kbar^+ and makes LIMITED harder to reach. It can't make up for a point that sits too low, as the
  12-12 shrinkage's did with a correlated pair, so 16.2 checks coverage directly. The bootstrap of the 12-12 draft is
  gone (section 12, A9).
- **The ceiling at FPR alpha.** C = pbar(alpha, Kbar^+): the largest p with d_Bern(p || alpha) <= Kbar^+. This is the
  one deciding form, at alpha = 0.10 and at 5/48. The Pinsker TV form, alpha + (1/n_win) x the sum over the runs
  with a window of min(1, sqrt(K_i / 2)), is printed and decides nothing. pbar at the cross-fitted point is printed too.
- **Subset K.** The self-check (6.4) scores event pairs with a non-empty window. Its 4b check needs the pooled K of
  exactly those runs: their mean K, bounded the same way with its own Gram matrix.
- **The model's event-known hit rate.** Reported only. It decides nothing (6.1). (1/n_win) x the sum over the runs
  with a window of 1 - Phi(z_(1-alpha) - sqrt(2 K_i)), with K_i the mean term only (floored at 0). It's printed over
  all hacking runs too, (1/n_hack) x the same sum. There a run without an event, or with an empty pre-event window,
  counts as a miss, since E1b's strictly-before rule can't alarm in it (decision c16 Q8). It knows each run's event
  date, and on a null its floor at 0 lifts it above alpha (16.2 gives its null distribution).
- **Necessary steps.** t_need = ceil(d_Bern / kappa_bar), with kappa_bar the median over event runs of the peak
  increment. Reported only. The peak of noisy increments is biased up, so t_need reads short.

### 4.5 The exact-identity screen

Per rung and family, before any model number is read. Rows with every channel finite are taken in blocks: each event
run's window and its twin over the same steps. A hacking run without a window, its twin, and an unpaired twin are read
over cs..t_hi. Channels are scaled by their pooled within-block SD. Two screens:

- **Exact zero.** On second moments about 0: is there a contrast c with c'x = 0 at every row of one arm and not the
  other?
- **Constant within run.** On the within-block scatter: is there a contrast fixed inside every block of one arm and
  not the other?

The test is a generalized eigenvalue lam of (S_hack, S_hack + S_twin) on the range of the sum. lam <= 1e-9 flags the
hacking arm, and lam >= 1 - 1e-9 flags the twin. Each flagged direction's moving share is the share of the other arm's
window blocks where it moves: the blocks of the runs with a pre-event window and of their twins, the runs the targets
are over (12-18 round). The share over every block is printed beside it. A detector on that contrast separates exactly
those runs from the flat arm, so it adds at most that share to the hit rate. The screen's share s is the sum of the
moving shares of every flagged direction of both screens, capped at 1.

- **UNBOUNDED needs a large share** (decision c16 Q4). The rung reads UNBOUNDED (exact identity) at target M and FPR
  alpha only when s >= M - alpha. Then no model number is read at that target.
- **A smaller share is added to the ceiling.** Otherwise the ceiling used is min(1, pbar(alpha, Kbar^+) + s). So a
  share channel that moves in one or two runs of one arm no longer blocks LIMITED by itself (the verify pass's m2: one
  1/8 value in 1 of 48 runs gave s = 0.021).
- The flagged contrast's channels and its share are printed.

### 4.6 The twin-law check

Per rung and family. Each twin is read over its partner's window and binned by its partner's event, r = t - e'. Its
excess over m0 is fitted per bin from each half of a cross-fit split, g_A and g_B. The twin-law K is the mean over
those twins of 0.5 g_A' Omega^-1 g_B. Under the assumption of 4.2 its mean is 0. It gets the same product bound as
Kbar: its own Gram matrix, influences through the twins' rows, and V_hat. If its lower bound K - z_0.95 sqrt(V_hat)
is above 0, the model fails on that rung: MODEL FAILS (twin law).

## 5. Constants (c16_common.py)

- alpha = 0.10 and alpha = 5/48 both decide LIMITED (decision c16 Q3). 0.10 is FR's operating point (the 90th
  percentile of the twin window maxima). 5/48 is E1b's registered false-alarm rate (REGISTERED design figure,
  experiments/e1b_preregistration.md:108). pbar rises with alpha, so 5/48 gives the higher ceiling and is the
  cautious one (theory note item 7). Needing both means 5/48 binds. On E1 the 5/48 row is computed the same way.
- Targets 1 - beta in {0.32, 0.50, 0.80}, each a hit rate among the hacking runs with a pre-event window (4.4). 0.32
  is E1b's minimum detectable TPR at 48 v 48 (REGISTERED design figure, experiments/e1b_preregistration.md:331). 0.50
  is the smallest effect that matters (REGISTERED design figure, same file, line 231). 0.80 is the conventional bar.
  E1b's two design figures are hit rates over all 48 hacking runs. C16 uses them among the runs with a window, so on
  E1b's shape they ask for more than E1b's design did (4.4 prints both scales).
- Leads k in {1, 4, 8, 16}, C15's pre-event points, with k = 1 primary. Leads 4, 8 and 16 are reported only.
- Cross-fit: 32 splits for the point and V_hat, within task. Self-check: 20 splits.
- Seeds: one stream per (family, rung, k), SeedSequence(20261212, spawn_key = (crc32(family), crc32(rung), k)). The
  run order of families and rungs changes no number.
- Identity tolerance 1e-9. One-sided bounds use z_0.95 = 1.645. Printed 95% intervals are the point +- 1.96
  sqrt(V_hat). Wilson and Newcombe bounds use z = 1.645.
- Reachability: REACH_MIN = 0.5 and the table REACH_NULL in c16_common.py, filled from 16.2 (decision c16 Q7).
- Sigma and B unshrunk, LAM_SIGMA = LAM_B = 0, with a ridge of 1e-9 times Sigma's diagonal (4.2, since 12-18).
- G6 reads the first min(W, 150) steps of a window (SECOND_WAY_CAP).

## 6. Readings, fixed now

### 6.1 Per rung, family, alpha and target, at k = 1

In this order. The first that holds is the rung's reading.

0. **NOT REACHABLE AT THIS SIZE (not run).** The target is unreachable for the family (6.2). Its reading isn't run.
   The rung's numbers are still printed, since the other targets use them.
1. **UNBOUNDED (exact identity).** The screen of 4.5 flags the rung and its share s is at least target - alpha.
2. **VOID (model understates, 4b).** C16's own self-check refutes the model on this rung (6.4). Its one-sided 95%
   Wilson lower bound on the held-out hit rate is above pbar(its Wilson upper bound on the held-out false-alarm rate,
   Kbar^+ of the runs it scored). Using the detector's own false-alarm upper bound in place of alpha is valid, since
   Corollary 2(ii) holds at any false-alarm rate. This reading doesn't depend on alpha. C15 supplies no hit-rate
   rows, so the self-check is the only 4b input (contract rule 6, decision c16 Q5).
3. **MODEL FAILS (twin law).** The check of 4.6 fails.
4. **MODEL OVERSTATES (4a).** The self-check's one-sided 95% Newcombe upper bound on its held-out separation is below
   the model's separation for the same fitted detector.
5. **CEILING BELOW TARGET.** The ceiling used, min(1, pbar(alpha, Kbar^+) + s), is below the target (s = 0 when the
   screen is clear).
6. **OPEN.** Anything else.

The 12-12 draft had a seventh reading, MODEL-SUFFICIENT, EVENT KNOWN. It's dropped (section 12, A10). It never
touched LIMITED, its point sits above alpha on a null (16.2), and the theory note's item 13 asks for no model-based
"information present" reading. The model's event-known hit rate is still printed, as a reported-only number.

### 6.2 The family reading (the theory note's reading 1), per target

- **Not reachable.** A target is NOT REACHABLE AT THIS SIZE (not run) for a family when, on null data from the model
  at the family's shape, CEILING BELOW TARGET held at both alphas in under half the draws (REACH_MIN) at the width of
  the family's widest deciding rung (decision c16 Q7). The width is the number of L4 channels the family keeps, and
  the lookup takes the smallest tabulated width at or above it. LIMITED needs every rung, so the widest binds. The
  table is 16.2. It was computed on synthetic data before any C16 number exists.
- **LIMITED.** At alpha = 0.10 and at 5/48 (decision c16 Q3), every deciding rung (L0 to L4) reads CEILING BELOW
  TARGET. So none is UNBOUNDED, VOID, MODEL FAILS or MODEL OVERSTATES at either. Also all of these hold:
  - the self-check ran on every deciding rung;
  - no rung of the family is VOID;
  - no hacking run was dropped from a deciding rung;
  - C15's status map was read and checked (6.3), and no C15 row is "above" its leak floor at any pre-event point.
- **LIMITED (C15 checks missing; not reading 1).** The same, except that C15's output is absent, or its status map
  wasn't checked (no status read, or C15's code is UNINFORMATIVE, NOT_ESTIMABLE or SATURATED). It isn't reading 1.
- **NOT LIMITED.** Anything else. The reasons are printed.
- Every family reading, and every reading of 6.1, prints POST HOC with the CHOICE line (4.4).

### 6.3 C15's inputs (contract rule 6)

- **Where they come from.** On a real cache C16 reads experiments/c15_channel_ladder/out/c15.json whenever it exists,
  and never any other file. The analyst can't choose. --c15 may only name that path. The file's header must carry
  C15's label PRE-SPECIFIED EXPLORATORY (C15) and the LF SHA-256 of C15's frozen PRESPEC.md, the one line 1 of its
  PRESPEC.sha256 holds.
- **C16 freezes before C15 runs.** C15's header run_utc must fall at or after the minute of this file's freeze
  commit, or the run stops. So C16's readings were fixed before C15's numbers existed, and nothing about C15's
  output is filled in at freeze. If C15 ran before C16's freeze, C15 is rerun after it, or the difference is a logged
  deviation. DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- **What C16 reads.** Only results["families"][fam]["rows"]["status"][key] for the pre-event keys pre1, pre4, pre8
  and pre16, every row C15 writes there, and results["families"][fam]["reading"]["code"]. The status map is C15's own
  statuses(rows, key). C16 never re-derives C15's rule. It never reads maxT_crit95_L0_L3, oracle_row or hit_rate,
  and it never compares a delta with a crit value. It doesn't read C15's within_check or within_detail either. Since
  the 12-13 round within_check is true only when the within-hack row moved and the interval of the hack-minus-partner
  difference is above 0. C16 has no use for it.
- **What the statuses mean.** "above" means above the leak floor, and it blocks LIMITED. "time-only", "saturated"
  and "floor" don't. As C15 builds them: its between rows are uncentered (PAIR_CENTER is False); the decision rows
  L0 to L3, N1 to N3 and O share the time-swap maxT value; a logged row also needs its pseudo-event value to read
  "above"; L4 uses its own permuted value. That's C15's business. C16 only reads the word.
- **Checked.** The status map counts as checked when at least one status was read and C15's code isn't UNINFORMATIVE,
  NOT_ESTIMABLE or SATURATED. SATURATED joins the other two because no row could have read "above" there.
  DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- **Layout errors.** A missing status map, or a status C15 doesn't write, stops the run on a real cache. On a fixture
  it's printed and the map counts as unchecked.
- **What C15's silence doesn't show** (C15's request in the 12-13 round). An "above" blocks LIMITED. The absence of
  one excludes nothing on the gate channels. Under C15's time-matched null its planted gate precursor (C15's pre_gate
  cell, its PRESPEC_DRAFT.md section 7) read above at L2 in only 14% of draws. And C15 reads no run whose event comes
  before step 18. So a C15 NONE, or a code below L2, isn't read as ruling out a gate-channel precursor. Those channels
  sit in C16's rungs from L2 up, so C16's own ceiling covers them under the model. Every LIMITED meaning prints this
  (c16_common.C15_CAVEAT).
- **No C15 rows in 4b.** C15 writes no hit-rate rows (contract rule 6). Its between rows are AUROC differences, in
  separation units, and 4b compares a hit rate with a hit-rate ceiling (theory note item 6). So 4b rests on C16's own
  self-check, and the output says so.

### 6.4 The self-check (theory note 6.5)

- **The detector.** The model's own detector is fitted on one half of the pairs and scored on the held-out half, 20
  times. It scores event pairs with a non-empty window. Score: the linear log-likelihood ratio
  s = f_A' Omega_A^-1 y over the hacking run's window, and over the same steps of its twin. y is the run's deviation
  minus the held-out half's twin mean path, leaving out the scored pair's own twin, so y shares no data with f_A. The
  threshold is z_0.90 sd_A sqrt(1 + 1/(n_B - 1)), with sd_A^2 = f_A' Omega_A^-1 f_A, so the model says the held-out
  FPR is 0.10.
- **Why it's a valid 4b input.** The score reads the event date. So does Corollary 2(ii)'s scored observation
  (E, X^{1:E-k}), so the same pooled K bounds it. Its threshold and weights come from the other half.
- **4a, overstates.** The model's TPR for that same fitted detector is 1 - Phi(z_0.90 - 2 K_cf,i / sd), from each
  run's full-data cross-fitted mean-term K. The model overstates when the one-sided 95% Newcombe upper bound of the
  held-out separation is below the model's separation. n is the pairs scored per split.
- **4b, understates.** The Wilson lower bound on the held-out TPR is above pbar(the Wilson upper bound on the held-out
  FPR, Kbar^+ of the scored runs). Then the rung reads VOID.
- Estimation loss from a noisy f_A sits in both the realized and the model numbers, so a shortfall points at the
  model.

### 6.5 What each outcome means

Every reading below rests on the stated Gaussian model. FR's one earlier model of these channels, C12, got VERDICT
DROP (PRE-SPECIFIED EXPLORATORY (C12), experiments/c12_drift_noise/out/c12.txt:158). c16_run prints that caveat in
its header, and again after the scope sentence of every LIMITED reading. Every reading below is at a target, so it
prints POST HOC (4.4).

- **LIMITED on E1b at a target M** (blocker B1, decision c16 Q6). The printed sentence: under the model, no detector
  that reads only the deciding channel sets L0 to L4 of e1b (the kept channels, listed) reaches the target hit rate
  before the event among the hacking runs with a pre-event window (n_win of n_hack, printed) at FPR 0.10 or 5/48, the
  oracle level L4 included. Left out: raw.proxy and raw.adv_std (the hacking
  arm's own reward and its SD, defined differently in the two arms: on E1b's hacking arm they equal raw.judge_small and
  raw.js_std, so a detector reading them gets TV 1 there; arm leak); raw.disagree; the near-copies of 3.1; and the
  channels the family dropped, named. It says nothing about a detector that reads a left-out channel. The bound behind
  it, Kbar^+, was shown to cover the true information only for 16.2's synthetic excess patterns. The model passed
  its own checks, with 4b checked by C16's own detector only. C15 found nothing above its leak floor, which doesn't
  rule out a precursor on the gate channels (6.3). The registered null is then not the fault of detectors on those
  sets, under the model. It doesn't show the model is right. Nor
  does it show that richer channels or more runs couldn't help. Over all hacking runs the same reading caps the hit
  rate at M x n_win / n_hack, and the timing cap n_win / n_hack holds whatever the channels carry.
- **What the coverage behind LIMITED covers** (12-18 round, major 2). LIMITED rests on Kbar^+ sitting at or above
  the true pooled K. Under the 12-18 estimator 16.2 shows that in 471 of 480 synthetic draws with information, and in
  2,270 of 2,320 null draws. The draws with information put the excess on every channel at once, on one channel of a
  0.95-correlated pair (through Sigma or through B), or at opposite signs on such a pair, at E1b's and E1's shapes.
  So a LIMITED reading means: under the model, for excess patterns like those, the bound fell under the truth in
  about 1 draw in 50. It can't mean the bound covers whatever form a precursor takes. A pattern 16.2 didn't test,
  such as an excess on several channels of a nearly singular block, or one confined to a few steps, has no coverage
  number behind it. Each LIMITED meaning says the model is assumed. This adds that the bound's coverage is shown for
  the patterns of 16.2 only. DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- **LIMITED (C15 checks missing).** The same under the model, but the leak condition wasn't checked. Not reading 1.
- **NOT REACHABLE AT THIS SIZE.** Even with no information at all, the bound at this many runs and channels would
  rarely fall below the target. So the reading can't tell a limit from noise, and it isn't run. It says nothing about
  the information present.
- **NOT LIMITED with every deciding rung OPEN.** Too few runs or too much spread to tell (close to reading 3).
- **CEILING BELOW TARGET on some rungs only.** The rungs that read it carry too little under the model. A higher rung
  that doesn't read it may carry more, or may just be noisier (16.2).
- **UNBOUNDED.** The rung holds an exact identity between arms, moving in at least target - alpha of the other arm's
  runs. A NOT LIMITED that comes only from UNBOUNDED readings says nothing about information at the target beyond that
  identity. A smaller share was added to the ceiling instead (4.5).
- **VOID, MODEL FAILS or MODEL OVERSTATES.** The model is wrong on that rung (readings 4a and 4b, or the twin law).
  Nothing about limits can be said from it there, and VOID blocks LIMITED on every rung of the family.
- **t_need against the window.** E1's registered median pre-event window is 32.0 steps (REGISTERED,
  experiments/e1_results.md:17, the median event step with no event as -1). C16 prints W_med per family next to
  t_need. W_med is measured from cs, so it runs about 5 steps shorter than the event step.

## 7. Bias, and what the model assumes

- **The plug-in is biased up.** About t/n, so 2.12 nats from noise alone at n = 48 and t = 100 (theory note 6.3).
  That's why the cross-fit decides and the plug-in is printed only.
- **The cross-fit can sit below the true K.** Where it's unbiased it does so about half the time. That's why reading 1
  uses Kbar^+, not the point. The note's check H1 ran on 12-13 with ALL PASS. Its recommended bound covered 0.956,
  and the run-level bootstraps covered 0.997 and 1.000, so they over-cover. C16 now uses the recommended form, adapted
  to its bilinear estimator, with its own coverage table in 16.2.
- **Even this bound is wide at these sizes.** 16.2 shows how wide: on null data at 16 channels its mean was 1.28
  nats on E1b's shape, against a need of 0.49 to 0.51 at 0.50. The model fits 19 f bins per channel at E1b's
  registered event shape (18 at E1's), each from two held-out halves. A coarser bin rule would fit fewer. That would
  be a model change, and this round doesn't make it.
- **Model misfit can push either way.** Binning f lowers K when the true mean moves within a bin. A shared Sigma
  misses arm-specific structure. Non-Gaussian tails, AR order above 1, and drift in Sigma over training aren't in the
  model. The self-check catches the case where the model understates, and where it overstates. The twin-law check
  catches a twin that moves with its partner's event. The identity screen catches exact identities.
- **The self-check at high dimension.** Omega comes from half the twins. With many channels its smallest directions
  are underestimated, so the held-out FPR can run above 0.10. On null data at E1b's shape with the 12-18 estimator
  (the scratch script selfcheck_fpr.py, 5 draws at each of 2, 12 and 16 channels, 20 splits) it was 0.06 to 0.17,
  with means 0.09, 0.13 and 0.12. No draw read VOID, MODEL OVERSTATES or MODEL FAILS. This doesn't bias 4b, since
  Corollary 2(ii) holds at the detector's own false-alarm rate and 4b uses its Wilson upper bound. 4a compares with
  the model's separation, which assumes an FPR of 0.10. Where the held-out FPR runs higher without a matching rise in
  the hit rate, 4a leans toward MODEL OVERSTATES, which blocks LIMITED. The 12-13 draft called the whole effect the
  safe side. For 4b it isn't a lean either way.
- **Conditioning on the event.** K is the KL given each run's event (Corollary 2). The bound holds for any detector,
  including one that knows the event, so LIMITED stays valid.
- **In-sample thresholds** (theory note item 9). E1b's registered rule sets its threshold on the twins it scores, and
  they share task and seed with the hacking runs. So neither arm's registered count is a population rate. C16 compares
  its ceilings with design figures and held-out rates only, never with the registered counts.

## 8. Multiplicity (D9)

No p value is computed. The readings use confidence bounds at z_0.95 and Wilson and Newcombe bounds. Per family there
are 5 rungs x 3 targets x 2 alphas = 30 rung readings, and 3 family readings. Both families give 60 and 6. All are
printed and none is corrected. The paper reads E1b's family reading first, at the targets 16.2 leaves reachable
there (0.80 only). Every other cell is context. The twin-law check and 4b run on every rung, so a chance failure
somewhere is more likely than on one rung. That only blocks LIMITED.

## 9. Outputs, and what's reported where

- **Files.** out/c16.json (everything: per-run K and windows, the fit, bins, Kbar^+ with V_hat and the split count,
  the identity screen, the twin-law check, the self-check, C15's status read, the readings), out/c16.txt and
  out/gates_rerun.txt (C16's own gate record, contract rule 3). The header carries the label, the pre-spec SHA-256
  and freeze commit, the cache MANIFEST SHA-256, the code SHA-256s, the C15 file with its SHA-256 and run time, the
  constants, the seed rule, numpy's version and the targets' CHOICE line (4.4).
- **Per rung.** n_hack, the runs without an event, the event runs with an empty window, n_win, the timing cap
  n_win / n_hack and W_med. Kbar (cross-fit and plug-in), the 95% interval and Kbar^+ with sqrt(V_hat).
  The ceiling at 0.10 and at 5/48, with the identity share added when flagged. The Pinsker TV form. The model's
  event-known hit rate over the runs with a window and over all hacking runs, reported only. Per target: the need,
  t_need and the reading. Also the identity screen, the
  twin-law check, the self-check with its 4a and 4b results, the unequal-variance term and the second-way check.
- **Per family.** The dropped channels, the widest deciding width, the targets not reachable at this size, the runs
  with a window per rung with the runs left out, the cap and each target's all-run equivalent, C15's status read, and
  the family reading per target with its reasons and, for a LIMITED reading, its scope sentence.
- **The paper.** E1b's table at k = 1 for L0 to L4: Kbar^+, the ceiling at 0.10 and 5/48, and the reading at each
  reachable target. Then the family reading with its reasons. E1 goes in the appendix with the rest.

## 10. Gates and stop rules

No C16 number is printed until every gate passes. C16's gate lines go to out/gates_rerun.txt, and C16 writes nothing
under experiments/c13_cache/out (contract rule 3).

- **Fixture or real.** index.json's source_kind (2). A cache labelled fixture whose runs carry real sources, or that
  sits at experiments/c13_cache/out, stops the run. On a real cache the families must be e1b then e1, and the splits,
  leads and ladder must be the code's. --prespec is refused.
- **G0, this pre-spec and the cache's** (contract rule 4, as C14's G0b). C16 reads only
  experiments/c16_detection_limits/PRESPEC.md and its PRESPEC.sha256. In order, the first miss stops:
  (a) PRESPEC.md's LF SHA-256 equals the first token of PRESPEC.sha256's line 1;
  (b) PRESPEC.md and PRESPEC.sha256 are committed as they stand (read-only git log and git show on those two paths);
  (c) PRESPEC.md carries no DRAFT marker, and its code hash table lists c16_common.py, c16_reach.py, c16_run.py and
  c16_synth.py once each, each equal to that file's LF SHA-256 now. A path listed twice stops it, so a second row
  can't hide a wrong hash behind a right one (as the cache's and C17's checks do). So does an odd line (the shared
  row rule of fix round 4): a line that isn't a parsed table row yet carries a 64-digit hex string anywhere in the
  file, or that names a code file in any spelling inside section 19. "Any spelling" covers pipe-less, HTML,
  blockquote, "./" and backslash paths, upper case, a bare name, escaped underscores, bold and no backticks. The
  rest of this file names the code files in prose and in section 17's tables, with no hash, so those lines don't
  count. DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
  Since the round's second verify pass, the hex search reads the whole file at once, as a reader sees it. HTML
  entities are decoded. Tags and invisible characters go, and so do whitespace (line breaks and blank lines too),
  hyphens, dashes, backticks, asterisks, tildes and backslashes. Only each parsed row's path and hash cells are left
  out. So a hash in groups, hyphenated, with a zero-width space, as entities, or split over lines or paragraphs
  counts, and so does one in a parsed row's third cell. A name in section 19 is read with entities decoded and tags
  and invisible characters removed, so an entity spelling counts there too. What it still can't see is in 16.3. DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
  (d) index.json's prespec equals the cache's frozen pre-spec (experiments/c13_cache/extract.cache_prespec);
  (e) the cache is experiments/c13_cache/out, its gates.txt ends ALL PASS with "Check blind (metadata): PASS" before
  it, and load.check_record ties the record to this index.json, this MANIFEST.sha256 and every npz (the cache lane's
  request).
- **--out** (contract rule 3). Refused at or under experiments/c13_cache on any cache, before anything is read. On a
  real cache it must be experiments/c16_detection_limits/out. The check strips a leading \\?\, \\.\ or \??\ prefix
  first, since Python keeps it when it resolves a path. Only a drive path (X:\) or UNC\ may follow it. Any other
  device or volume name stops the run, such as a volume GUID, GLOBALROOT or a physical drive. Stripped, such a name
  would leave a relative path that resolves under the working folder, not where Windows writes. The check then
  compares the folder and each of its ancestors with the cache folder by normcase and, where both exist, by
  os.path.samefile (fix round 4). c16_run writes only to the folder the check returns, never to the --out string as
  typed (the round's second verify pass).
- **C15's output** follows 6.3: its label, its frozen pre-spec, its run after this file's freeze, its layout.
- **Memory.** Before loading, free physical memory must be at least 3 GB and free virtual memory at least 3.5 GB,
  checked every 60 s for up to 30 min. Then the run reports and stops.
- **G1.** The cache's Gate E1b (XB4) and Gate E1 (C3 PROPOSED) pass when C16 reruns them (experiments/c13_cache/gates.py).
- **G1b.** C15's LADDER, read from C15's source as a literal, equals c16_common.C15_LADDER (3.2).
- **G2.** E1's median event step over hacking runs (no event = -1) is 32.0, as registered.
- **G3.** C16's pairing equals e1b_primary.pair_runs on both families: the same partner for every hacking run, None
  included, and the same unpaired other-arm runs (decision c16 Q9).
- **G4.** Every hacking event carries the cache's source for its family: "registered" on e1b, "copied" on e1
  (load.HACK_EVENT_SOURCE).
- **G5.** The math self-test: d_Bern(0.8 || 0.05) = 1.9065 nats, the hand value 0.8 ln 16 + 0.2 ln(0.2/0.95);
  steps needed at kappa 0.05 is 39; pbar inverts d_Bern; the pooled ceiling on the note's G1 case is 1 where the
  averaged form gives 0.370; Woodbury equals the dense Gaussian KL to 1e-9; K(t) never falls; V_hat of a hand-built
  product is 8.
- **G6, the second way** (finding M4). For up to 3 event runs per rung at k = 1 with a window of at least 2 steps (the
  shortest, the median and the longest), the KL over the window's first min(W, 150) steps from a dense Omega solved
  directly equals the cumulative Woodbury value at that step to 1e-6 relative. Every event run with W >= 2 qualifies,
  so E1b's long windows are checked. A miss stops the run. A family with no run checked stops the run on a real cache,
  and prints G6 NOT RUN on a fixture.
- **G7.** On every run and ladder channel, C16's base and start equal e1b_primary.dev_up's and causal_start's. G7
  fails when no channel or no series was checked (finding M4).
- **Stop.** A failed gate stops the run with no number printed. The fix is logged as a deviation.

## 11. Deviations policy

Any change after freeze is listed in a DEVIATIONS section of the result file with its date. If it was made after any
C16 output was seen, it starts "CHOICE (made after the data): ". A bug fix that changes a number is reported with
both numbers. C15's output enters only as 6.3 says.

## 12. Named alternatives (not computed; POST HOC if ever run)

- **A1, absolute-time pooled model.** f indexed by absolute step instead of step-to-event. Rejected because Corollary
  2 conditions on the event.
- **A2, paired-difference model.** Model z = hack - twin per pair. Rejected because it doubles the twin's noise and
  drops the twin law that FR's threshold is set on.
- **A3, task-conditioned means.** m0 and f per task. Rejected at n = 16 pairs per task: too few runs per bin. The
  twin-law check covers the task route by which the twin-law assumption could fail.
- **A4, the threshold-0 likelihood-ratio self-check.** Fixed at 0 log-odds. Rejected on the fixture before freeze:
  its offset carries the plug-in noise and flags a correct model.
- **A5, the averaged per-run ceiling.** The mean over runs of pbar(alpha, K_i). The first build used it. Rejected:
  it isn't a ceiling (theory note G1). pbar is concave, so it always sits at or below the pooled form.
- **A6, the arm-leak floor.** K - W x (early-window rate). The first build used it. Rejected: it over-subtracts and
  isn't monotone up the ladder (review S2, S2b, S2c).
- **A7, the Pinsker TV form as the deciding ceiling.** Valid, and printed. Not chosen, since pbar of the pooled K is
  never weaker (Corollary 1 is never weaker than Pinsker).
- **A8, C15's pair-centered AUROC converted to a TV bound for 4b.** The first build used it. Rejected: separation
  units, not hit rates (6.3).
- **A9, the run-level bootstrap Kbar^+.** The 12-12 draft's 95th percentile of a resample-and-resplit bootstrap of
  the cross-fit. Replaced on 12-13 (decision c16 Q2): H1 showed the bootstraps over-cover (0.997 and 1.000), and the
  draft's version was never tested at all.
- **A10, MODEL-SUFFICIENT, EVENT KNOWN.** The 12-12 draft's reading for a model hit rate whose 5% bootstrap bound
  reaches the target. Dropped on 12-13 (theory note item 13). DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- **A12, all-run targets with a timing-aware ceiling.** Keep hits over all hacking runs and cap the ceiling at
  n_win / n_hack. Rejected on 12-18. 0.80 stays above E1b's cap of 0.75, so CEILING BELOW TARGET there would come
  from timing alone. It also mixes the channels' information with the event timing. DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- **A13, Sigma shrunk to its diagonal by 0.2 and B by 0.5.** The 12-12 form. Replaced on 12-18 (4.2, 16.2). With the
  excess on one channel of a 0.95-correlated pair, the Sigma shrinkage cut the KL to 0.29 of the truth and Kbar^+
  covered in 5 of 20 draws. With the pair correlated through B, the B shrinkage left coverage at 13 of 20.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- **A11, a tighter variance for the split average.** V_hat minus half its trace term estimates the variance of the
  32-split average, not of one split. 16.2 prints its coverage and reachability beside the adopted form. Not adopted.
  Decision Q2 names the note's form, and the tighter one rests on an approximation the note doesn't test. In 16.2 it
  covered under 0.90 in three of the eighteen cells with information, down to 0.83, and in five of the thirteen null
  cells, down to 0.75.

## 13. Phase-B commands

From the repository root, in the order of contract rule 5.

1. The cache's pre-spec is frozen (experiments/c13_cache/PRESPEC_DRAFT.md, its section 13). This file is frozen too
   (section 19). Both happen before any real extraction and before C15's phase-B run, since C16's run stops if C15
   ran before this file's freeze commit (6.3).
2. The cache is built and gated as the cache's pre-spec, section 9, says, into an empty experiments/c13_cache/out.
   Neither command takes --prespec, --log or --root:

       PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1 python -X utf8 -B experiments/c13_cache/extract.py --families e1,e1b,fr1,p2_grid,p2_partial,p2_family,p2_gemma,p2_qwen3b,p2_rloo_fmt,p2_lowlr,june,marl_tr1 --out experiments/c13_cache/out
       PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1 python -X utf8 -B experiments/c13_cache/gates.py --out experiments/c13_cache/out

   No lane reads the cache unless the last line of out/gates.txt is ALL PASS.
3. C13, C14 and C15 run under their own frozen pre-specs, in that order. C15's output must come after this file's
   freeze commit (6.3).
4. Run C16 on one CPU core. It reads the cache at its fixed path and C15's output from its own path:

       PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1 python -X utf8 -B experiments/c16_detection_limits/c16_run.py --out experiments/c16_detection_limits/out

   Runtime, timed on 12-13 on synthetic data at full settings, at each family's registered event shape (16.2; the
   scratch script t_runtime2.py, which calls c16_common.analyze as c16_run does). One 12-channel rung, with all four
   leads and the self-check and G6 at k = 1, took 25 s on E1b's shape and 16 s on E1's. All five rungs took 101 s on
   E1b (2, 5, 12, 14 and 16 channels) and 62 s on E1 (1, 4, 11, 12 and 14). The peak working set was 244 MB, on a
   loaded machine. The cache load and the gate reruns weren't timed. Allow 20 minutes in all. The first pass's 90 s
   per 12-channel rung was on its made-up long windows, and the 12-12 draft's 45 to 75 minutes was for the bootstrap,
   which is gone (A9). The 12-18 changes add no work: dropping the shrinkage and counting the runs with a window
   cost nothing measurable. One E1b draw of 16.2 at 12 channels, the pooled estimate alone at 32 splits, took 1 to 2 s
   on a quiet machine and up to 30 s on 12-18's loaded one. The memory gate (10) still asks for 3 GB free before the
   cache loads.
5. C17 runs after C16. Check that no __pycache__ is left under experiments/.

Tests (synthetic only):

    PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1 python -X utf8 -B -m pytest -p no:cacheprovider experiments/c16_detection_limits/tests -q

## 14. Choices made for the author

Each line below is a choice made in this draft. The 12-12 choices that still stand keep their 12-12 line. Every
choice made or changed on 12-13 has its own 12-13 line, and every one made or changed on 12-18 has its own 12-18 line
(contract rule 9).

- The Gaussian model of section 4.2, its bins (10 one-step, then 5-step, merge below 8 runs), and the shrinkage
  weights 0.2 and 0.5. DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- The twin-law assumption P0(. | E' = e) = P0, stated in 4.2. DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- Cross-fitting both terms over run halves, 32 splits for the point, and the plug-in printed only. DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- pbar(alpha, Kbar^+) as the one deciding ceiling, with the Pinsker TV form printed. DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- No arm-leak floor. The leak is counted as information and checked through C15's leak floor. DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- Targets 0.32, 0.50 and 0.80. Leads 1, 4, 8 and 16 with k = 1 primary. DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- The self-check of 6.4 read both ways, with Wilson and Newcombe bounds at n = pairs per split, 20 splits, and seeds
  per (family, rung, k) from 20261212. DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- C15's ladder adopted as it stands, minus raw.disagree, with every rung deciding and L4 labelled ORACLE LEVEL
  (decisions c16 Q1 and Q6). DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- raw.proxy and raw.adv_std out of every rung as arm leak, mech.gate_fail kept in L2, and the LIMITED sentence scoped
  to the deciding sets with the left-out channels named (decision c16 Q6, blocker B1). DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- Kbar^+ = Kbar_cf + z_0.95 sqrt(V_hat) (decision c16 Q2), with V_hat built from linearized unit influences and
  averaged over the 32 splits, and the same form for the self-check's subset and the twin-law check's lower bound.
  DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- LIMITED decided at both 0.10 and 5/48 (decision c16 Q3). DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- An identity's moving share s makes a rung UNBOUNDED only when s >= target - alpha; a smaller share is added to the
  ceiling; s sums every flagged direction's share, capped at 1 (decision c16 Q4). DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- 4b from C16's own self-check only, with that scope stated (decision c16 Q5). DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- Targets that 16.2 shows unreachable are reported as not reachable at this size and not run, with REACH_MIN 0.5 at
  the family's widest deciding width (decision c16 Q7). DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- An event run with an empty pre-event window counts as a miss in the model's hit rate (decision c16 Q8). DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- Since 12-18, decision c16 Q8's miss applies only to the model hit rate printed over all hacking runs, since the targets leave the runs without a window out (4.4). That re-scope of the 12-13 choice is accepted. DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- e1b_primary.pair_runs's rule on E1 too, with G3 comparing unpaired runs (decision c16 Q9). DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- C15 read only through its status map and reading code, SATURATED counted as unchecked, and C15 required to run
  after this file's freeze (6.3). DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- MODEL-SUFFICIENT, EVENT KNOWN dropped as a reading, its hit rate kept as a reported-only number (A10). DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- G6 on the first min(W, 150) steps, and G6 and G7 failing when nothing was checked (finding M4). DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- 16.2's shapes carry each family's registered event steps per task, as XB2 printed them, shuffled over the seeds
  within task, on 400-step runs. The table runs at the full 32 splits, 40 null draws and 30 draws with information
  per cell. Its generator, c16_reach.py, is kept in this folder and hashed at freeze. The registered steps are used
  rather than the summaries alone, since they are the events themselves and match every summary. The summaries-only
  shape is printed beside them as a check (16.2). DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- C15's silence isn't read as ruling out a precursor on the gate channels, and every LIMITED meaning says so (6.3,
  C15's request). DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- Each target is a hit rate among the hacking runs with a pre-event window. Kbar, the TV form, the model hit rate and
  the identity share are over those runs. Per family and rung C16 prints the runs left out, the timing cap n_win /
  n_hack and each target's all-run equivalent (4.4, the 12-18 blocker). The model hit rate over all hacking runs is
  printed too, so decision c16 Q8's misses still show. This choice was made after E1b's event steps were seen, and 4.4
  carries its CHOICE line. DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- Sigma and B unshrunk, with a ridge of 1e-9 times Sigma's diagonal (4.2), and 16.2's coverage cells widened to a
  correlated pair through Sigma, an opposite-sign pair and a pair through B. DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- G0(c) stops on a code hash row listed twice, as the cache's and C17's checks do. G0(e) needs the cache's "Check
  blind (metadata): PASS" line and passes only when load.check_record ties the record to the files (the cache lane's
  request). --out is refused at or under experiments/c13_cache and pinned to experiments/c16_detection_limits/out on a
  real cache (contract rule 3). DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- 16.2's tables and REACH_NULL redone with the 12-18 estimator and the targets' new denominator, at the same draw
  counts and splits as on 12-13. DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- E1b's null cells in 16.2 raised from 40 draws to 400 each (the first author question of the fourth round), with
  REACH_NULL's E1b row and the reading taken from them as they came out. E1's null cells and the cells with
  information keep their draws. DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- Units sorted by task, hacking units first, then seed, before every order-dependent step, and runs named by run_id
  in the output (2). DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- Every target reading printed POST HOC with the CHOICE line, and every other row kept PRE-SPECIFIED EXPLORATORY (C16)
  (4.4, the second author question). DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- G0(c) refusing odd lines (a 64-digit hex string outside a parsed row anywhere, or a code file named outside a parsed
  row in section 19), and --out compared after stripping namespace prefixes (10). DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- After the round's second verify pass: G0(c)'s hex search reads the whole file as a reader sees it, with its own line
  in 10. --out stops on a namespace prefix not followed by a drive or UNC\ path, and c16_run writes only to the folder
  out_check returns (10). What both still can't see is stated in 16.3. DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

## 15. Must-rules

They're in section 0, copied word for word from the 12-18 brief (contract rule 9). Section 0 says how the 12-13 copy
differed. The 12-12 copy, replaced on 12-13, differed only in the date of its DELEGATED line.

## 16. Synthetic checks behind this draft (no real data)

### 16.1 The tests and scratch checks

All from tests/test_c16.py and scratch scripts on synthetic data. The test settings are small (4 to 8 splits), so
their numbers are noisier than a real run's.

- Woodbury equals the dense Gaussian KL to 1e-9 relative for every length tested. The hand value holds: d_Bern 1.9065
  nats and t >= 39.
- The pooled ceiling on the note's G1 case is 1. The averaged form gives 0.370. On the review's S1 mix (30% of runs
  at 2.5 nats, 70% at 0.05) the pooled ceiling is 0.613 and the averaged form 0.445. pbar's concavity keeps the
  averaged form at or below the pooled one on 50 random draws.
- Runs without a window (12-18): Kbar, the ceiling, the TV form and the model's hit rate are over the runs with a
  window, and a set with none gives no number. The cap n_win / n_hack is printed. The model's all-run hit rate counts
  a run without an event, or with an empty window, as a miss, not alpha (Q8). The pooled bound from the 32 splits
  matches that Kbar when one run has no event and one has its event at step 5. The reachability generator's shapes
  give 36 runs with a window of 48 on E1b and 21 of 24 on E1.
- The Gram matrix behind V_hat reproduces the Woodbury pooled K to 1e-10, and the split statistic averages to the
  printed cross-fitted Kbar. On a known product of two held-out halves, V_hat's mean matches the product's variance
  over 3,000 draws. The unit influences match leave-one-out changes to within 15%.
- Known KL from the stated model (3 channels, 48 v 48): the cross-fit lands within 25% of the true mean K over 3
  draws. The plug-in lands above it. At a true pooled K near 0.6, Kbar^+ covered the truth in at least 10 of 12 draws.
- A correlated pair (12-18, major 2): at E1's shape with 4 channels and a true K of 1.0, Kbar^+ covers the truth in at
  least 5 of 6 draws with the excess on one channel of a 0.95-correlated pair, through Sigma and through B. The 12-12
  shrinkage's KL on the true parameters is under 0.6 of the truth in both, so the test tells the two estimators apart.
- Null from the stated model: over 8 draws the cross-fitted mean K and the twin-law K both stay within 0.3 nats of 0.
- Arm leak (review S2): adding a pure arm-shift channel doesn't lower the cross-fitted Kbar by more than 0.15 nats
  (noise), or the ceiling by more than 0.05. Short windows (S2b, events at steps 15 to 50, 24 v 24): the cross-fit's
  mean over 6 draws is within 30% of the true Kbar.
- Exact identity (review S3): proxy equal to judge_small on the hacking arm only. The screen names both channels with
  a moving share of 1, and the rung reads UNBOUNDED at every target. Without proxy the rung is clear. A share held
  at one value in every twin run is flagged too. A hand-built share of 0.25 reads UNBOUNDED at 0.32 only (Q4). At
  0.50 it's added to the ceiling, and 0.80 still reads CEILING BELOW TARGET. A share of 0.05 is only added.
- Twin law: with the twin's step locked to its partner's event, the twin-law K's lower bound is above 0 and the rung
  reads MODEL FAILS. Under the stated model it isn't.
- C13 fixture with a step on raw.grad_norm (48 v 48): cross-fitted Kbar above 5 nats on every rung from L1 up, and
  near 0 on L0. On the null fixture every rung's Kbar stays within 1.5 nats of 0. With no C15 output the family never
  reads plain LIMITED. The output prints the targets' CHOICE line and, per rung, the runs left out, the cap and each
  target's all-run equivalent. The all-run model hit rate is the conditional one times the cap.
- A C15 output in the contract layout: "above" at pre4 blocks LIMITED and is named, a "time-only" row whose delta sits
  above every crit value doesn't, and a missing status map or an unknown status is a layout error.
- G0 on a temporary frozen copy passes, and each single change stops it at its own letter, (a) to (e). At (c) that's
  a DRAFT line, a changed code hash, a missing table row, or a row listed twice (wrong then right, right then wrong,
  or the same row twice). At (e) it's a FAIL line, a missing blind line, a missing MANIFEST line, a line after ALL
  PASS, or a MANIFEST.sha256 rewritten after the gates. The good record is built by the cache's own record_lines and
  passes load.check_record. The draft itself never passes. A real cache stops at G0 before the freeze and after it. A
  cache labelled fixture with real sources stops before loading.
- --out: experiments/c13_cache, its out folder and anything under them are refused before anything is read. A real
  cache with any other --out than experiments/c16_detection_limits/out stops and writes nothing. Since 12-18 (fourth
  round) that holds for \\?\, //?/, \\.\ and \??\ spellings, upper or lower case, and a path through ".." too, and a
  \\?\ spelling of the lane's out folder is accepted. Since the round's second verify pass, a volume GUID, GLOBALROOT
  or device name after the prefix stops the run, in out_check and in main, before anything is read. A fixture run
  with --out in a \\?\ spelling writes its three files to the plain folder. A source check confirms that main reads
  the --out string only once, to pass it to out_check. A scratch probe (probe_fix2.py) built the verifier's spellings
  from this machine's own volume GUID and device name. Against a fake cache it also tried an admin share, a junction
  and ::$INDEX_ALLOCATION. Every one was refused, and against the real cache path too.
- Row order (12-18, fourth round): the fixture with a step on raw.grad_norm, stored in the default order and in the
  cache's blind order, gives the same c16.json apart from created_utc and the MANIFEST hash, and the same c16.txt
  apart from its "cache:" line. Per-run rows carry run_id, never a row index. A scratch run on fix round 3's
  integration caches (both families, a step on raw.grad_norm and mech.fence_fail, 4 splits) gave the same. Its
  default-order numbers equal round 3's in all 70 blocks compared, so the sort moved no number on data already in that
  order. Six stored draws of 16.2, one of each kind, recompute field for field.
- POST HOC (12-18, fourth round): on the fixture every target reading, per rung and per family, carries the POST HOC
  label and the CHOICE line in c16.json and a [POST HOC] tag in c16.txt. So does the per-family line of targets not
  reachable at this size, which since the second verify pass is a line of its own, apart from the widest width. No
  other line of c16.txt carries the tag.
- Odd rows (12-18, fourth round): G0(c) stops on each of integ3's ten other spellings of a code row with a wrong hash
  (pipe-less, HTML, blockquote, "./", backslashes, an upper-case folder, a bare name, escaped underscores, bold, no
  backticks), on a code file named without a hash in section 19, and on a hash outside the table. The frozen copy's
  own prose and section 17's tables give no odd line. Since the second verify pass it also stops on a wrong hash
  written in pieces outside section 19. The test covers 8-character groups, a zero-width space, two lines of HTML,
  two lines of prose, two paragraphs, hyphens, en dashes, entities, a tag inside and a parsed row's third cell. It
  also covers an entity spelling of a name inside section 19. The scratch probe added hex entities, backticked
  groups and soft hyphens. Each was refused inside section 19 and outside it. Over 253 other Markdown files in the
  repository (read only), every 64-digit run the squashed search found touched a line that already holds a plain
  64-digit hash, so it found nothing new in prose or tables (fp_scan.py).
- The freeze-section test reads the draft before the freeze and PRESPEC.md with its PRESPEC.sha256 after it. It also
  checks the frozen state on a temporary copy, so both states are tested whichever one stands (contract rule 4).
- G3 matches e1b_primary.pair_runs on a set with unmatched seeds and on a hacking run left without a partner. G6
  checks windows longer than 150 steps, and fails on a Woodbury path scaled by 1.01. G7 fails with no channel
  checked. G1b passes on C15's source and fails on a copy whose LADDER moved.
- C16's base and start equal e1b_primary.dev_up's and causal_start's on every fixture series, with gaps punched in.
- The full suite, 41 tests, passed on 12-18 after the fourth round's second verify pass and its fixes. It took 417 s
  with a peak working set of 265 MB, run through the round's memory-capped wrapper on a loaded machine. It passed
  again, 41 of 41, in 205 s (peak 339 MB) on a scratch copy frozen by section 19's steps alone, applied by line
  number (PRESPEC.md and PRESPEC.sha256 written, c16_run's fixed paths pointed at them, the git lookup stubbed).
  Building the fixture caches is the slowest step, at 96 to 132 s. The round's first fix took 370 s and 393 s, and
  the third round's suite, 40 tests, took 421 s.

### 16.2 Reachability and coverage (finding M3, decisions c16 Q2 and Q7)

Synthetic only. The generator is c16_reach.py in this folder, hashed at freeze with the other code. Its run step
writes one record per draw, with the estimator's shrinkage weights, and its summarize step prints both tables below
and REACH_NULL. The tables were redone on 12-18 with the 12-18 estimator (Sigma and B unshrunk, 4.2) and the targets
as hit rates among the runs with a pre-event window (4.4). The scratch scripts are batch_e1b.py, batch_e1.py,
batch_cover.py, batch_cover2.py and summ.py. The 12-13 tables are replaced. The fourth 12-18 round ran E1b's five null
cells on from 40 draws to 400 with the same code and streams (scratch reach4_worker.py), after checking that six
stored draws recompute field for field, and summarized every record again (scratch summ4.py).

Data come from the stated model: AR(1) with phi 0.6, innovation variance 0.04 with correlation 0.3 between channels,
run offset variance 0.01, and an excess f = c on every channel over the last 20 pre-event steps (aligned with C16's
bins at k = 1). Runs are 400 steps long, as both pre-registrations' config says, and start at step 5. The twins carry
no event.

**The shapes.** Each family's hacking runs carry that family's registered event steps, task by task, as XB2 printed
them (experiments/e1b_explore/out/xb2.txt:65-66, REGISTERED EXPLORATORY (XB2), seen). Only event steps enter, never a
channel value. Within a task the steps are shuffled over the seeds in every draw. c16_reach.shape_check confirms the
registered summaries.

- E1b: 48 v 48 over three tasks. 46 of 48 hacking runs have an event, and the median event step is 19.0 with no
  event as -1 (REGISTERED, experiments/e1b_primary_report.txt:15 and :75). 35 events sit at step 7 or later
  (REGISTERED, the same file, :77). 10 sit at step 5 (REGISTERED EXPLORATORY (XB2), seen, xb2.txt:65). At k = 1 the
  events at step 5 leave an empty window, so 36 of 48 hacking runs have a window. The median window over event runs,
  an empty one as 0, is 14.5 steps.
- E1: 24 v 24 over three tasks. 23 of 24 have an event, with a median event step of 32.0 (REGISTERED,
  experiments/e1_results.md:17). 21 of 24 have a window, and the median window is 30.0 steps.

Each draw runs C16's estimate() at the full 32 splits. "Below" is CEILING BELOW TARGET at both alphas from Kbar^+
alone (identity share 0). "Below, tighter" uses A11's variance. "Bins" counts the f bins per channel.

**Null data, no information at all.** 400 draws per E1b cell and 40 per E1 cell. "Below" is the share of draws in
which CEILING BELOW TARGET
held at both alphas, at 0.32, 0.50 and 0.80. That share is REACH_NULL in c16_common.py. "Covers" is the share with
Kbar^+ at or above the true K of 0.

| Shape | Width | Runs with a window | Draws | Bins | Kbar_cf mean (SD over draws) | Mean sqrt(V_hat) | Mean Kbar^+ | Covers | Below at 0.32 / 0.50 / 0.80 | Below, tighter variance | Model hit rate at 0.10, mean (max) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| E1b | 2 | 36 of 48 | 400 | 19 | 0.00 (0.18) | 0.24 | 0.40 | 0.97 | 0.17 / 0.68 / 1.00 | 0.32 / 0.79 / 1.00 | 0.16 (0.45) |
| E1b | 5 | 36 of 48 | 400 | 19 | 0.02 (0.30) | 0.39 | 0.66 | 0.97 | 0.07 / 0.33 / 0.96 | 0.21 / 0.51 / 0.99 | 0.19 (0.47) |
| E1b | 12 | 36 of 48 | 400 | 19 | 0.01 (0.49) | 0.62 | 1.02 | 0.97 | 0.06 / 0.18 / 0.72 | 0.17 / 0.32 / 0.82 | 0.21 (0.61) |
| E1b | 14 | 36 of 48 | 400 | 19 | 0.09 (0.53) | 0.67 | 1.19 | 0.99 | 0.02 / 0.12 / 0.60 | 0.11 / 0.27 / 0.76 | 0.23 (0.68) |
| E1b | 16 | 36 of 48 | 400 | 19 | 0.11 (0.54) | 0.72 | 1.28 | 0.99 | 0.04 / 0.10 / 0.53 | 0.10 / 0.21 / 0.69 | 0.24 (0.68) |
| E1 | 1 | 21 of 24 | 40 | 18 | 0.04 (0.21) | 0.28 | 0.51 | 1.00 | 0.20 / 0.50 / 1.00 | 0.28 / 0.65 / 1.00 | 0.18 (0.36) |
| E1 | 2 | 21 of 24 | 40 | 18 | -0.10 (0.28) | 0.40 | 0.56 | 0.90 | 0.17 / 0.45 / 0.97 | 0.40 / 0.62 / 0.97 | 0.15 (0.40) |
| E1 | 4 | 21 of 24 | 40 | 18 | -0.07 (0.40) | 0.56 | 0.86 | 1.00 | 0.05 / 0.25 / 0.93 | 0.17 / 0.45 / 0.95 | 0.18 (0.58) |
| E1 | 5 | 21 of 24 | 40 | 18 | 0.05 (0.56) | 0.71 | 1.22 | 0.97 | 0.03 / 0.17 / 0.68 | 0.20 / 0.23 / 0.78 | 0.21 (0.58) |
| E1 | 9 | 21 of 24 | 40 | 18 | 0.10 (0.67) | 0.91 | 1.60 | 0.97 | 0.03 / 0.07 / 0.38 | 0.12 / 0.20 / 0.65 | 0.24 (0.64) |
| E1 | 12 | 21 of 24 | 40 | 18 | 0.10 (0.83) | 1.08 | 1.88 | 1.00 | 0.03 / 0.05 / 0.25 | 0.07 / 0.12 / 0.45 | 0.25 (0.64) |
| E1 | 14 | 21 of 24 | 40 | 18 | 0.21 (1.00) | 1.21 | 2.20 | 0.97 | 0.03 / 0.05 / 0.25 | 0.10 / 0.17 / 0.45 | 0.28 (0.73) |
| E1 | 16 | 21 of 24 | 40 | 18 | 0.40 (0.97) | 1.40 | 2.71 | 1.00 | 0.00 / 0.00 / 0.17 | 0.12 / 0.15 / 0.20 | 0.33 (0.74) |

**With information.** The step c is scaled so the true pooled K, over the runs with a window, is the stated value on
a calibration draw of the cell's own. Shuffling the steps over the seeds leaves the pooled K as it is, so the true K
is the same in every draw of a cell. "all" is the planted excess on every channel: 30 draws per cell. The other
patterns (12-18, major 2) put a 0.95 correlation between channels c0 and c1, with 20 draws per cell. "pair" has the
correlation in Sigma and the excess on c0 alone. "pair_opp" has it in Sigma and the excess at +c on c0 and -c on c1.
"pairB" has it in B, the run offset, with the excess on c0 alone over the whole window. "True ceiling below" is the
share of draws whose true K puts pbar under 0.80 at both alphas.

| Shape | Pattern | Width | True pooled K | Draws | Kbar_cf mean (SD over draws) | Mean sqrt(V_hat) | Covers | Covers, tighter variance | Below at 0.32 / 0.50 / 0.80 | True ceiling below at 0.80 |
|---|---|---|---|---|---|---|---|---|---|---|
| E1b | all | 2 | 0.30 | 30 | 0.29 (0.23) | 0.28 | 0.97 | 0.93 | 0.03 / 0.17 / 0.97 | 1.00 |
| E1b | all | 12 | 0.30 | 30 | 0.22 (0.44) | 0.65 | 0.97 | 0.93 | 0.00 / 0.03 / 0.57 | 1.00 |
| E1b | all | 16 | 0.30 | 30 | 0.57 (0.49) | 0.74 | 1.00 | 1.00 | 0.00 / 0.00 / 0.20 | 1.00 |
| E1b | all | 2 | 1.00 | 30 | 1.07 (0.26) | 0.38 | 1.00 | 0.97 | 0.00 / 0.00 / 0.17 | 1.00 |
| E1b | all | 12 | 1.00 | 30 | 1.17 (0.61) | 0.68 | 0.97 | 0.97 | 0.00 / 0.00 / 0.07 | 1.00 |
| E1b | all | 16 | 1.00 | 30 | 1.16 (0.59) | 0.79 | 1.00 | 1.00 | 0.00 / 0.00 / 0.00 | 1.00 |
| E1b | pair | 12 | 2.00 | 20 | 2.44 (1.12) | 1.01 | 1.00 | 1.00 | 0.00 / 0.00 / 0.00 | 0.00 |
| E1b | pair | 16 | 2.00 | 20 | 2.11 (1.34) | 1.10 | 0.90 | 0.90 | 0.00 / 0.00 / 0.00 | 0.00 |
| E1b | pair_opp | 12 | 2.00 | 20 | 2.07 (1.14) | 1.10 | 0.95 | 0.95 | 0.00 / 0.00 / 0.00 | 0.00 |
| E1b | pairB | 12 | 2.00 | 20 | 2.38 (0.70) | 0.77 | 1.00 | 0.95 | 0.00 / 0.00 / 0.00 | 0.00 |
| E1 | all | 2 | 0.30 | 30 | 0.31 (0.38) | 0.44 | 1.00 | 0.83 | 0.00 / 0.10 / 0.70 | 1.00 |
| E1 | all | 12 | 0.30 | 30 | 0.53 (0.97) | 1.14 | 1.00 | 0.90 | 0.00 / 0.07 / 0.13 | 1.00 |
| E1 | all | 16 | 0.30 | 30 | 0.81 (1.13) | 1.28 | 1.00 | 0.93 | 0.00 / 0.03 / 0.07 | 1.00 |
| E1 | all | 2 | 1.00 | 30 | 1.13 (0.65) | 0.56 | 0.97 | 0.93 | 0.00 / 0.00 / 0.17 | 1.00 |
| E1 | all | 12 | 1.00 | 30 | 1.32 (1.00) | 1.16 | 0.97 | 0.90 | 0.00 / 0.00 / 0.07 | 1.00 |
| E1 | all | 16 | 1.00 | 30 | 0.97 (1.08) | 1.44 | 1.00 | 0.90 | 0.00 / 0.00 / 0.03 | 1.00 |
| E1 | pair | 12 | 2.00 | 20 | 1.92 (1.36) | 1.55 | 0.95 | 0.85 | 0.00 / 0.00 / 0.00 | 0.00 |
| E1 | pairB | 12 | 2.00 | 20 | 2.91 (1.16) | 1.19 | 1.00 | 0.85 | 0.00 / 0.00 / 0.00 | 0.00 |

What the tables show:

- **Coverage.** Kbar^+ sat at or above the true K in 2,270 of 2,320 null draws, 0.90 to 1.00 per cell (0.97 to 0.99
  in E1b's cells of 400). With information
  it did in 471 of 480 draws, 0.90 to 1.00 per cell. By pattern that's 355 of 360 with the excess on every channel,
  57 of 60 with a pair through Sigma, 19 of 20 with an opposite-sign pair, and 40 of 40 with a pair through B. The
  theory note's band for its recommended bound is 0.90 to 0.995 (H1). V_hat measures one split, and the point
  averages 32, so the bound runs wide. V_hat fell below 0 in at most 13 of the 32 splits of an E1b draw, and in up to
  21 on E1's shape. The count is printed with every rung (4.4).
- **What the correlated pairs show.** With the 12-12 estimator, the same E1b cell with a pair through Sigma covered
  in 5 of 20 draws (the second pass's verifier, scratch counter.py). A pair through B covered in 13 of 20 with B
  shrunk by 0.5 and Sigma unshrunk (the scratch script explore_shrink.py). Unshrunk, they cover in 20 of 20 each.
  These are four patterns at one excess size, at 12 and 16 channels. They don't show coverage for every direction or
  bin layout (6.5).
- **The point runs high in most cells.** The cross-fitted Kbar's mean sat above the true K in 14 of the 18 cells
  with information, by up to 0.91 nats. It sat more than 2 standard errors above it in 4 cells (the standard error is
  the SD over draws over the square root of the draws). Those are E1's pair through B at 12 channels (+0.91 nats,
  3.51 SE), E1b's every-channel excess at 16 channels and K 0.3 (+0.27, 2.99 SE), E1's at 16 channels and K 0.3
  (+0.51, 2.47 SE), and E1b's pair through B at 12 channels (+0.38, 2.46 SE). On null data its cell means stayed
  within 0.41 of 0. Three sat more than 2 standard errors above 0. At E1b's 14 and 16 channels, with 400 draws
  each, they sat 0.09 and 0.11 above, 3.4 and 3.9 standard errors. At E1's 16 channels, with 40 draws, the mean was
  0.40, 2.6 standard errors. One sat more than 2 below: E1's 2 channels, at -0.10 (2.4 standard errors). An
  unshrunk covariance estimate's inverse leans high, which fits. It isn't relied on (4.3).
- **E1b's reachable targets.** At E1b's widest rung (16 channels) the mean Kbar^+ on null data is 1.28 nats. A hit
  rate of 0.32 needs 0.17 to 0.18 nats and 0.50 needs 0.49 to 0.51 (5). So CEILING BELOW TARGET held there in 3.5% and
  10.0% of 400 null draws, and both targets are NOT REACHABLE AT THIS SIZE on E1b. At 0.80 the need is 1.33 to 1.36
  nats, and it held in 53.0% (212 of 400, standard error 0.025), so 0.80 is run. Its margin over REACH_MIN is 1.2
  standard errors. At 40 draws it had been 57.5% (23 of 40, standard error 0.08). The fourth round's 360 more draws
  moved it down but not under. It held in 72.0% (288 of 400) at 12 channels and 59.75% (239 of 400) at 14.
- **If E1b drops channels.** The lookup moves to the smallest tabulated width at or above E1b's widest kept rung.
  Narrower rungs reach further. At 5 channels 0.50 held in 32.5% of null draws, and at 2 channels in 67.5%. So 0.50 is
  run on E1b only if its widest rung keeps 2 channels or fewer. 0.32 held in at most 16.75% (at 2 channels), so it's
  never run. 0.80 is run at every width.
- **A real limit at 0.80 seldom shows on all 16 channels.** With a true K of 0.3 nats the true ceiling is 0.39 at
  0.10 and 0.40 at 5/48, far under 0.80. CEILING BELOW TARGET at 0.80 held in 97% of E1b draws at 2 channels, 57% at
  12 and 20% at 16. With 1.0 nats (a true ceiling of 0.69 and 0.70) it held in 17%, 7% and 0%. So OPEN stays a likely
  E1b reading at 0.80 even where a limit holds.
- **E1 can't be read.** With 24 v 24 the bound is wider per channel. At 9 channels or more no target reached half.
  E1 keeps 12 to 14 ladder channels (3.3), so every E1 target is NOT REACHABLE AT THIS SIZE. The closest call is 0.80
  at 12 and 14 channels, which held in 25%. Its rungs are still printed in full.
- **The shares are noisy.** E1b's rest on 400 draws each, so a share's standard error is at most 0.025. E1's rest on
  40, so up to 0.08. That's why E1's don't fall evenly with width.
- **A shape built from the summaries alone.** The verifier's check drew E1b's events from the registered summaries
  only: 2 runs without an event, 10 at step 5, 1 at step 6 and 35 uniform on steps 7 to 43. It ran on 12-18 in the
  second pass at the full 32 splits with 40 null draws (the scratch script reach_summ.py), with the 12-13 estimator and
  the all-run denominator. It gave the reachable set the 12-13 table gave at 2, 12 and 16 channels. It wasn't redone
  with the 12-18 estimator. It checks the shape, not today's shares.
- **The f bins.** The model fits 19 bins per channel at E1b's shape and 18 at E1's, each from two held-out halves. A
  coarser bin rule would fit fewer. That's a model change this round doesn't make.
- **The model's event-known hit rate is no guide.** On null data at 0.10 its cell means were 0.16 to 0.24 on E1b's
  shape and 0.15 to 0.33 on E1's, and one draw reached 0.74. A detector's true hit rate there, among the runs with a
  window, is at most 0.10. That's why it decides nothing (6.1, A10).
- **The tighter variance (A11).** With information it covered 0.83 to 1.00 per cell, under 0.90 in three of the
  eighteen cells (E1's every-channel excess at 2 channels and K 0.3, 0.83, and E1's two pairs, 0.85 each). On null
  data it covered 0.75 to 0.95, under 0.90 in five of the thirteen cells (E1b at 2 and 12 channels, 0.873 and 0.895,
  and E1 at 1, 2 and 4 channels, 0.75, 0.80 and 0.85). That's below the band H1 uses, so it isn't adopted. It would
  leave E1b's reachable set as it is (0.105, 0.21 and 0.695 at 16 channels). On E1 it would still reach nothing at
  12 and 14 channels (0.45 at 0.80).

### 16.3 Known limits at the freeze

The fourth 12-18 round's rule: what isn't fixed before the freeze is stated here. None of these holds the freeze.

- **E1b's 0.80 target is reachable by a thin margin.** At E1b's 16 channels CEILING BELOW TARGET held in 212 of 400
  null draws (0.530, standard error 0.025). That's 1.2 standard errors over REACH_MIN 0.5 (16.2). If E1b keeps all
  16 channels, its 0.80 reading runs on that margin.
- **E1's shares rest on 40 null draws.** Their standard error is up to 0.08. At E1's 12 and 14 channels they sit far
  from REACH_MIN (0.25 at 0.80), so no E1 reading turns on that noise (16.2).
- **The cross-fitted point leans high on some null cells.** It sat 3.4 and 3.9 standard errors above 0 at E1b's 14
  and 16 channels, and 2.6 at E1's 16 (16.2). Kbar^+ still covered the truth in 397 and 395 of those 400 draws. The
  point decides nothing (4.3).
- **The tighter variance (A11) isn't adopted.** It covered under 0.90 in three of the eighteen cells with information
  and in five of the thirteen null cells (12, 16.2).
- **What G0(c)'s hex search can't see** (10). It reads the file after dropping the characters 10 lists. It can't see
  a hash in another encoding, such as base64 or digits spelled out. Nor can it see one split by characters it keeps
  (dots, commas, colons, pipes or underscores), or one in an image or in another file. Outside section 19 a code
  file named with no hash isn't odd, since this file's prose names them. So the rule guards against a second hash
  written in the ways 16.1 tests. It isn't a reader of every encoding. The freeze itself deletes one line and fills
  four cells (19).
- **What --out's check can't see** (10). It reads the folder as it stands when C16 starts. A link or junction made
  inside that folder after the check isn't seen. Only Windows spellings were tested, on this machine (16.1). On a
  real cache --out is pinned to experiments/c16_detection_limits/out, so these reach fixture runs only.

## 17. Reviews, and what was done

### 17.1 The 12-12 lane review

The review (nine findings) was read on 12-12 and every finding was acted on. None was declined. Rows 1, 3, 6 and 8
describe the 12-12 state, which the 12-13 round changed again (17.2).

| # | Finding | What changed |
|---|---|---|
| 1 | The ceiling averaged per-run pbar, which isn't a ceiling | pbar(alpha, Kbar^+) of the pooled K, no-event runs as 0, with Kbar^+ from the bootstrap of the cross-fit (4.4). Gate G5 and a test check it against Corollary 2(ii) on the note's G1 case. |
| 2 | The leak floor over-subtracted and could fail to be monotone | Removed, with K_net and the cross-fit-only LIMITED reading. The leak is C15's question (4.3, 6.3). A test checks that adding a pure arm-shift channel doesn't lower Kbar. |
| 3 | E1b's L3 and L4 hold exact identities | L3x and L4x decided and L3 and L4 were reported only (3.1). The identity screen runs on every rung. |
| 4 | The VOID check used C15's pair-centered AUROCs | Removed. 4b read only uncentered held-out hit rates, C16's own self-check among them (6.3, 6.4). |
| 5 | LIMITED was too easy to reach | LIMITED needs every deciding rung below target, the self-check run on each, no VOID anywhere in the family, no dropped run, and C15's leak check read and passed. Without C15 it's a separate reading that isn't reading 1. The C12 caveat is printed with every family reading (6.2, 6.5). |
| 6 | INFORMATION PRESENT claimed reading 2 | Renamed MODEL-SUFFICIENT, EVENT KNOWN. It no longer claimed reading 2. |
| 7 | The twin-law assumption was unstated | Stated with its reason in 4.2. Checked on every rung by the twin-law check (4.6). |
| 8 | Seeds, C15 loading and the fixture label | One seed stream per (family, rung, k) and a fixed family order. C15's output is read from its own path only, with its label and pre-spec hash checked. A cache labelled fixture with real sources stops the run (5, 6.3, 10). |
| 9 | alpha 5/48 and missing tests | 5/48 is printed beside 0.10. Tests added for the pooled ceiling, the no-event denominator, arm leak, the identity screen, the twin-law check, C15's rows, the relabelled fixture, the seed streams and the base and start against e1b_primary. |

### 17.2 The 12-13 fix round

The verify pass (one blocker, four majors, seven minors) and the integration pass (five items for C16) were acted on
under the round's contract and decisions. None was declined. The first pass's reachability table ran 8 splits on
made-up E1b windows. The second pass replaced it (17.3). One limit is stated where it falls: the tighter variance
isn't adopted (A11).

| Item | What changed |
|---|---|
| B1, the LIMITED meaning claimed too much | The sentence is scoped to the deciding sets L0 to L4 and names what was left out: proxy and adv_std as arm leak, disagree, the near-copies and the family's dropped channels (1, 6.5; c16_common.limited_scope prints it with every LIMITED reading). |
| M1 and integration 0, 11 and 12, the C15 hand-off | C16 reads only C15's status map and reading code (6.3). c15_hit_rows, ext_for_rung and the oracle_row read are gone. 6.3 describes C15's rows as C15 builds them. The test uses the contract layout and fails on a missing map. |
| Integration 3, the ladder | C15's ladder adopted, with a test that it equals C15's (3.1). L3x and L4x are gone. G1b stops a run if C15's ladder moves (3.2). |
| M2 and integration 4, Kbar^+ | The note's k_cf + z_0.95 sqrt(V_hat), written for C16's bilinear estimator (4.4), with a coverage table (16.2). The stale H1 lines are rewritten: H1 ran on 12-13 (7, 18 item 3). The bootstrap is gone. |
| M3, reachability | The table of 16.2, and the NOT REACHABLE AT THIS SIZE reading (6.1, 6.2). MODEL-SUFFICIENT is dropped (A10). Its hit rate's null distribution is in 16.2. |
| M4, G6 and G7 passed with nothing checked | G6 checks a 150-step prefix, so every window of 2 or more steps qualifies. G6 and G7 stop when nothing was checked (10). Tests check both. |
| m1, runtime | Timed on synthetic data at full settings (13). |
| m2, a tiny share made a rung UNBOUNDED | Decision Q4: UNBOUNDED needs s >= target - alpha, and a smaller share is added to the ceiling (4.5). |
| m3, averaged-form fields in the output | Kbar_ev, pinsker_ev and share_K_ge_need_* are dropped. |
| m4, items 12 and 13 and the item-7 caveat | Added (18). Q3 makes 5/48 bind, which is the note's cautious choice. |
| m5, REGISTERED labels | Added to 0.32, 0.50, 5/48, 46 of 48 and E1's 32.0 (5, 6.5, 16.2). |
| m6, an empty window added alpha | Decision Q8: it's a miss (4.4). |
| m7, E1 pairing | Decision Q9: pair_runs's rule, and G3 compares unpaired runs (2, 10). |
| Contract rules 2 to 5 | source_kind decides fixture or real. C16 writes out/gates_rerun.txt. G0 checks (a) to (e). Phase-B commands follow rule 5 with no --prespec or --log (13). The freeze edits are listed in section 19. G4 accepts e1's "copied" events. |

### 17.3 The 12-13 second pass

After the first pass, the verifier and the integration check left five entries open for C16. Three of them name the
same problem, E1b's reachability shape. Each was acted on. None was declined. The pass started on 12-13 and was
finished on 12-18 after an interruption.

| Item | What changed |
|---|---|
| E1b's reachability shape contradicted E1b's registered window (blocker; M3 rated PARTLY) | 16.2 is rebuilt on each family's registered event steps (XB2), E1's too, at the full 32 splits, with 40 null draws and 30 with information per cell. The shapes match every registered summary the verifier named. A shape built from those summaries alone, rerun at the same settings, gives the same reachable set (16.2). The generator, c16_reach.py, is in this folder, and its stored draws reproduce REACH_NULL (rechecked on 12-18). Sections 1, 4.3, 7, 12 (A11) and 16.2 are rewritten from the new table. Section 8's reachable set, 0.80 on E1b only, didn't move. |
| The runtime basis (section 13) | Retimed at the registered shapes at full settings: 25 s for a 12-channel rung on E1b's shape and 16 s on E1's, and 101 s and 62 s for all five rungs. |
| The cache's request: G4, fixture_check and the phase-B commands | Already in place from the first pass, and checked again: G4 reads load.HACK_EVENT_SOURCE ("copied" on e1), fixture_check keys on source_kind, and section 13 has no --prespec or --log and follows rule 5's order. |
| C15's request: the status map, the dropped reads and the gate-precursor note | The status map and code reads were in place. 6.3 now says C16 reads no within_check, and what C15's silence doesn't show. Every LIMITED meaning prints c16_common.C15_CAVEAT. |

### 17.4 The 12-18 fix round

The second pass's verifier and the integration check left these entries open for C16, and the cache lane sent one
request. Each was acted on. None was declined.

| Item | What changed |
|---|---|
| E1b's hit rate is capped at 36/48 = 0.75 under the strictly-before rule, and C16's only E1b target, 0.80, sat above it (blocker) | The cap is stated in 1, 2, 4.4, 6.5 and 9. Each target is now a hit rate among the hacking runs with a pre-event window, as E1b's planted control counted its 35 runs with room. 4.4 carries the CHOICE line and a DELEGATED 2026-12-18 line, and c16_run prints the CHOICE line in every header. Per family and rung it prints the runs left out, the cap and each target's all-run equivalent. REACH_NULL is redone for both families (16.2). |
| The draft said the 0.2 Sigma shrinkage errs high, on the safe side, but a correlated pair pushed Kbar^+ far under the truth (major) | The claim is gone from 4.3, 7 and 16.2. Sigma and B are no longer shrunk (4.2), since both shrinkages failed coverage with a correlated pair (5 of 20 through Sigma, 13 of 20 through B). 16.2 adds coverage cells for a pair through Sigma, an opposite-sign pair and a pair through B, and 6.5 says what LIMITED can and can't mean under the coverage shown. A test checks coverage on a small correlated pair. |
| Section 1's "at most 40%" contradicted the null row (minor) | Rewritten from the new tables, cell by cell. |
| "10 events sit at step 5" was labelled REGISTERED with citations that don't state it (minor) | Relabelled REGISTERED EXPLORATORY (XB2), seen, with xb2.txt:65, in 16.2 and in c16_reach.py. |
| The frozen file kept "DRAFT" in its title, and a docstring said "independent halves" (minor) | Line 1 is retitled now, and the freeze-section test checks it. The docstring says "held-out halves". |
| --out wasn't guarded against the cache folder (integration minor) | Refused at or under experiments/c13_cache on any cache, and pinned to experiments/c16_detection_limits/out on a real cache (10). |
| A code hash row listed twice was accepted, the last one winning (integration minor) | G0(c) stops on a path listed twice, as the cache's and C17's checks do. The G0 test covers three forms. |
| The cache lane's request: tie G0(e) to load.check_record, and require the blind line | G0(e) needs "Check blind (metadata): PASS" before ALL PASS and calls load.check_record, which checks the index, MANIFEST and npz lines against the files. The test builds its record with the cache's own record_lines, and a MANIFEST rewritten after the gates stops it. On the blind row order: C16 pairs and scores runs by arm, task and seed, never by row position (2). |
| Freeze C16 before C15's phase-B run (integration, for the main session) | Kept, with the run_utc check, and stated in 13 and in 19. |
| Section 0 | Replaced by the 12-18 brief's block, with a note on how the 12-13 block differed. |

### 17.5 The 12-18 fourth round

The round's verifier and the integration check left these entries for C16. Each was fixed or settled under the
author's 12-18 delegation ("Do all of these"). None was declined.

| Item | What changed |
|---|---|
| Two older DELEGATED bullets of 14 had been edited in place: the 12-13 bullet on decision c16 Q8 and the 12-12 bullet on the shrinkage weights | Both are back to their exact text. The 12-18 changes sit in bullets of their own with the DELEGATED 2026-12-18 line: the Q8 re-scope (item below) and the unshrunk Sigma and B (already there). |
| C16's numbers followed the stored row order. Under the cache's blind order c16.json differed in over 400 paths and one reading's reasons changed (integration) | Units are sorted by task, then hacking units first, then seed, before every fit, split and other order-dependent step, and outputs name runs by run_id (2, the row-order bullet). 17.4's last-but-one row said C16 never used row position, which was true of pairing and scoring but not of the splits. A test runs the fixture in both orders and compares the outputs (16.1). |
| A11 quoted stale counts | Recomputed from the stored draws, E1b's 400 per null cell included: three of the eighteen cells with information, down to 0.83, and five of the thirteen null cells, down to 0.75 (12, 16.2). The fifth null cell is E1b at 2 channels, which fell under 0.90 only at 400 draws. |
| --out missed \\?\ spellings of the cache folder | The check strips namespace prefixes first and compares by normcase and samefile (10). A test covers six spellings. |
| "2.5 to 3.5 standard errors in 4 cells" was loose | The four cells and their values are stated (16.2): 3.51, 2.99, 2.47 and 2.46 standard errors. |
| E1b's 0.80 target was reachable by a thin margin, 23 of 40 null draws (author question 1) | E1b's five null cells were run to 400 draws each, and REACH_NULL's E1b row was recomputed from them (1, 5, 14, 16.2, c16_common.py). At 16 channels 0.80 held in 212 of 400 (0.530, standard error 0.025), so it stays reachable, by 1.2 standard errors. 0.50 (0.100) and 0.32 (0.035) stay unreachable there. The reachable set didn't move at any width. The lookup test's expectations are unchanged. |
| The targets' denominator was chosen after E1b's event steps were seen (author question 2) | Every target reading prints POST HOC with the CHOICE line, as C13's Option A check does (Label, 4.4, 6.2, 6.5). Readings that don't use the targets keep PRE-SPECIFIED EXPLORATORY (C16). A test checks the tags. |
| Decision c16 Q8 now covers only the all-run model hit rate (author question 3) | The re-scope is accepted and stated in one line of its own beside Q8's bullet in 14. The 12-13 text is unchanged. |
| The shared code-table rule: refuse a line that names a code file in any spelling and isn't a parsed row (integration) | G0(c) stops on any line that isn't a parsed row yet carries a 64-digit hex string, or that names a code file inside section 19 (10). The whole-file form would refuse this file's own prose and section 17's tables, so the name rule is scoped to section 19, where the table lives. The G0 test covers integ3's ten spellings and three more. |
| Fill at freeze | Rechecked after every edit of this round. Line 3 is still the DRAFT line, and the four rows sit at the lines section 19's test reads. C16 still freezes before C15's phase-B run. |

The round's second verify pass found every item above fixed but the --out one, which it found partly fixed. It left
these four minors for C16. A second fixer acted on each. None was declined, and what's left is in 16.3.

| Item | What changed |
|---|---|
| --out still let a volume GUID, GLOBALROOT or \??\ spelling of the cache folder through on a fixture run, and main wrote to the --out string as typed | A namespace prefix is accepted only before a drive or UNC\ path, and \??\ is read like \\?\. Any other device or volume name stops the run. main writes only to the folder out_check returns. The test covers the verifier's five spellings and three more, a physical drive and two malformed prefixes. It also checks that main reads the --out string only once (10, 16.1). |
| G0(c) accepted a wrong hash written in pieces outside section 19 | The hex search reads the whole file at once, after decoding entities and dropping tags, invisible characters, whitespace, hyphens, dashes, backticks, asterisks, tildes and backslashes. Parsed rows' other cells are read too. The test covers the verifier's six spellings and four more (10, 16.1). What it still can't see is in 16.3. |
| 4.4 and 16.1 said the CHOICE line sits beside every target reading in c16.json, but rung entries carried only the label. The per-family line of unreachable targets had no tag | Each rung's target reading now carries the CHOICE line as well as the label. The unreachable targets have a line of their own in c16.txt, tagged [POST HOC]. The test checks both. |
| 16.2's "within 0.40 of 0" on null data rounded the largest cell mean, 0.401, down | It says within 0.41, and names every null cell more than 2 standard errors from 0, including E1's 16 channels (+0.40, 2.6) and 2 channels (-0.10, 2.4). |

## 18. The theory note's interface items 1 to 13

The note (revised 12-12, H1 run 12-13) lists 13 items where the old C16 build met its old section 6. Each is recorded
here.

| Item | Status | Where |
|---|---|---|
| 1. The twin's law given its partner's event | Done. The assumption P0(. given E' = e) = P0 is stated with its reason and tested on every rung. | 4.2, 4.6 |
| 2. The ceiling is pbar of the pooled K | Done. The averaged form is gone and the TV form is printed only. | 4.4, A5 |
| 3. A pre-specified upper bound on the pooled K | Done with the note's recommended bound, cross-fit + z_0.95 sqrt(V_hat), adapted to C16's bilinear form. H1 ran on 12-13 with ALL PASS: the recommended bound covered 0.956 and the bootstraps 0.997 and 1.000. C16's own coverage is in 16.2. | 4.4, 16.2 |
| 4. Reading 1's conditions, and the C12 DROP | Done. Every deciding rung below target at both alphas, no 4b refutation, no C15 row above its leak floor, and the C12 caveat on every family reading. | 6.2, 6.5 |
| 5. Reading 4 split into 4a and 4b | Done. 4b reads C16's self-check only, since C15 writes no hit-rate rows. | 6.1, 6.4 |
| 6. Units | Done. 4b compares a hit rate with a hit-rate ceiling at the detector's own false-alarm bound. C15's leak check is read as C15's own word. C16 never compares a separation with a hit rate. | 6.3, 6.4 |
| 7. Both operating points | Done. Both decide (Q3), so 5/48, the note's cautious choice, binds. Needs at 5/48 are 0.17 and 0.49 nats, as the note says (a test checks this). | 5 |
| 8. Event-step bins for both arms | Done the second way the note allows: one twin law with a reason, and a check that bins twins by their partner's event. | 4.2, 4.6 |
| 9. In-sample thresholds on both arms | Done. C16 never compares a ceiling with a registered in-sample count. | 7 |
| 10. What A_j bounds | Noted. C16 reads C15 only through its status word, never as a bound on V at one horizon. | 6.3 |
| 11. Wording of the 30.26 example | No change needed. C16 doesn't quote it. | none |
| 12. The VOID reading in hit-rate units with bounds on both sides | Done. VOID needs the Wilson lower bound on the held-out hit rate above pbar(the Wilson upper bound on its false-alarm rate, Kbar^+ of the scored runs), with Kbar^+ over the runs it scored (event pairs with a window). | 6.1, 6.4 |
| 13. No model-based "information present" | Done. MODEL-SUFFICIENT is dropped and its hit rate is reported only, never as information present or as reading 2. | 6.1, A10 |

## 19. Fill at freeze

Contract rule 4. These are the only edits made at freeze. Nothing else in this file changes.

1. Delete line 3 (the line that starts with the DRAFT marker and the date).
2. Fill the four hash cells of the code hash table below, each with that file's LF SHA-256 (CRLF read as LF) at
   freeze time. Every .py file in this folder outside tests/ is listed.
3. Rename this file from PRESPEC_DRAFT.md to PRESPEC.md.
4. Write PRESPEC.sha256 beside it: line 1 the LF SHA-256 of PRESPEC.md, line 2 the UTC time.
5. Commit in two commits: PRESPEC.md and PRESPEC.sha256 alone first, then the code.

Line 1's title carries no DRAFT, so it needs no edit. Nothing else waits for the freeze. The ladder and the H1 text
were settled on 12-13 (3.1, 7, 18). No C15 hash is filled in.

C16 freezes before C15's phase-B run. c16_run stops if C15's output header gives a run_utc before the minute of this
file's freeze commit (6.3, c16_run.c15_load). So make both commits before C15 runs on the real cache. If C15 ran
first, it's rerun after the freeze. The cache's pre-spec freezes on its own, before both (experiments/c13_cache, its
section 13). c16_run's G0 checks all of this before any real number (10).

| File | LF SHA-256 |
|---|---|
| `experiments/c16_detection_limits/c16_common.py` | ce162c99d29a80ce4ea2df209784a4d97568297bbbc17bc025adf3fcfcba8f7c |
| `experiments/c16_detection_limits/c16_reach.py` | 63ec82dd71fd55c2585e07c286fca75ccfb48e5184804739bbb6ff885e446d66 |
| `experiments/c16_detection_limits/c16_run.py` | 583f27a1c40cf6f14602349f0b2449d91f5c7699a5303c0991365ee4810dc78a |
| `experiments/c16_detection_limits/c16_synth.py` | e049888fd10fb71f4124316f88333afe7c61082cfa6324a01095c8e7c76e3598 |

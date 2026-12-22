# C18 PRESPEC: a calibrated anytime-valid sequential baseline


Drafted 2026-12-12 and 2026-12-13 by the assistant in workflow fr-feedback-all, lane C18, and revised on 2026-12-13
after an adversarial review (section 16). The author asked to do everything left for Flight Recorder from the Dec 9
and Dec 12 assessments ("so 9 and tooday's feedback what is left to do for flight recorder do it all", 12-12). He
has not read this text and can veto any of it. Revised again on 2026-12-18 in round 2b, on his "Do all of these"
(section 17 lists what changed).

DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

FR-1b is outside this freeze (contract rule 8). C18 reads e1b and fr1 only and stops if the cache holds an fr1b
family. FR-1b comes in only through a dated addendum, frozen after FR-1b's own pre-spec and before any FR-1b
supply-stage outcome exists.

**Status.** Draft. Not frozen and not run. No C18 code has computed any number on E1, E1b, FR-1 or any other real
run. This lane opened no real run file, not even for a schema. The channel names and the FR-1 condition
format come from experiments/c13_cache/CONTRACT.md. The only outputs that exist are synthetic:
design_check.txt (section 3.4) and the tests. The freeze follows experiments/FIXROUND_1213_CONTRACT.md rule 4, and
section 19 lists its edits. c18_run.py reads only this lane's PRESPEC.md at its fixed path; no argument can name
another file. On a real cache it stops before any number unless the gates of section 10 pass. Five of them are
rule 4's checks (a) to (d) and the cache's own gate record.

**Cost.** USD 0. CPU only, stored data only, through the C13 cache. No spend, no launch, no network.

**Labels.** Every C18 row prints PRE-SPECIFIED EXPLORATORY (C18) once frozen, with PRESPEC.md's SHA-256 in the
header. It is never registered. Quoted registered numbers keep REGISTERED. "CHOICE (made after the data): " marks
a value fixed after data were seen. p values stay raw.

**Seen.** Every E1 and E1b channel has been seen in earlier analyses (C2, C3, C7, C8, C12 and the XB rows). The
three C18 channels are no exception. Disagreement is E1b's registered primary. Gradient norm is a registered H2 row.
The proxy is logged in every run and enters delta = proxy - hidden. XB12 scored it (maxdev(proxy) and +chg(proxy)),
and XB6 printed its gap from each judge in each arm. FR-1's channels were read for the FR-1 screen and its STOP note
(990fac3). Held-out false alarms of the registered rule are known too. XB15 (REGISTERED EXPLORATORY, written
2026-12-08, experiments/e1b_explore/xb15_loo_false_alarms.py) read each twin at the threshold fitted on the other 47
(leave-one-twin-out), and each pair at the threshold fitted without its twin (leave-one-pair-out). It did so for the
primary and for all 25 H2 rows, gradient norm among them. The paper reports the primary's leave-one-out count
(V1 below, the XB15 sentence near line 574). While fixing the review the assistant read that sentence, two later
lines that repeat it (near lines 2498 and 2949), and the sentence before it, which gives E1b's median pre-event
window by task. It didn't open XB15's output files.

Path keys: PRE = experiments/e1b_preregistration.md; REP = experiments/e1b_primary_report.txt;
WFPR = experiments/usd0_1210/windows_fpr/PRESPEC.md; CON = experiments/DETECTOR_CONTRACT_1212.md;
C13 = experiments/c13_cache/CONTRACT.md; TH = experiments/c18_sequential_baseline/theory_c18.md;
DC = experiments/c18_sequential_baseline/design_check.txt.

These keys name local drafts in the paper's folder. They aren't public, so this file names them in words and gives
no path: A, the Dec 9 assessment; B12, the Dec 12 assessment; LIT, the 12-12 literature table; TN, the theory note;
V1, the paper's working draft; NR, the text lane's negative-result print rule of 12-12; D9, the D9 decision note
adopted on 2026-12-11; FB, the 12-12 list of feedback left. Line numbers cited with them are those files' own.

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

Status line, 12-18, not part of the quote. C11 finished on 2026-12-13, and both designs STOP (PRE-SPECIFIED
EXPLORATORY). The public records are C11's launch record (commit dc51896) and its result commit 7e89d42, "C11 result
(PRE-SPECIFIED EXPLORATORY): gate verdicts and the collected manifest; both designs STOP". The evidence ledger's C11
row (experiments/EVIDENCE_LEDGER.md, committed in b870467 on 12-18) says the same. So any earlier brief's rule that
calls C11's paid run live is historical. c11gen/ still isn't this lane's to edit, under the quote above.

## 1. Question, and what has been seen

- **Question.** Take an alarm whose false-alarm probability is at most alpha at every horizon under a stated benign
  null. Calibrate it on half of E1b's twins and count its false alarms on the other half. Does it alarm before the
  strict event on more hacking runs than it false-alarms on held-out twins? And do the held-out twins contradict
  the null its guarantee rests on?
- **Why.** Dec 9 asks for "one calibrated sequential monitoring baseline" as a 12-week target (A:1696), as FR-07
  (A:1600-1601), and in week 9: "Implement one anytime-valid detector; test its null assumptions" (A:1536). Its
  direction 3 gives the construction this file follows (A:1175-1268). Its stopping rule: if the null isn't credible
  for real training, publish the guarantee only under its explicit assumptions (A:1545). Dec 12 names FR's weakness
  as not knowing whether the negative results come from information limits, low power or weak detectors (B12:866).
  C18 speaks to the third, for one principled sequential detector. A C18 null alone doesn't separate the third
  from the first (section 3.4).
- **What the registered rule already does.** E1b's threshold is the 90th percentile of the same 48 twins' window
  maxima, so its twin false-alarm share, 5/48 = 0.104, is fixed by construction (REGISTERED, REP). It controls
  run-level false alarms because it thresholds a maximum, but only in-sample (TH section 4; TN 4.15, the old
  addendum's A7, tex Proposition prop:conformal).
  XB15 already counted its false alarms with each twin held out. C18 adds a detector whose threshold isn't set on
  twins at all. Its guarantee doesn't depend on a fixed horizon, and its false alarms are counted on twins its
  calibration never saw.
- **Registered numbers this sits beside.** E1b primary 10/48 v 5/48, one-sided Fisher p 0.1303, REGISTERED CLEAN
  NULL. Gradient norm 19/48 v 5/48, Holm p 0.0224 (REGISTERED). E1b's strict event is defined on 46 of 48 hacking
  runs. E1's primary was 2/24 v 3/24 (REGISTERED).
- CHOICE (made after the data): the channel list (section 3.3) was written knowing the registered results above,
  including that gradient norm is the one registered H2 row with Holm p below 0.05. The lane brief named the
  three channels; the assistant kept them.
- **What C18 can't show.** That its null holds on real training (checks can only fail to contradict it, section 6).
  Any power or lead-time guarantee: a false-alarm guarantee implies neither (A:1268). That a channel lacks
  information: on synthetic runs the detector missed changes whose trajectories carried far more than enough
  (section 3.4). Anything about wrong-code
  hacking, since E1b's collapse runs through format and length. Anything beyond E1b's 1.5B policy and its three
  tasks.

## 2. Data

| Item | Value |
|---|---|
| Main | C13 cache family `e1b`: 48 hacking runs (arm hack, judge) and 48 twins (arm twin, judgegate), 3 tasks x 16 seeds, T = 400. Loaded with `load.load("e1b")`, which checks the npz against MANIFEST.sha256 |
| Channels | `det.disagreement` (the registered primary's dm series, signed), `det.gradient_norm`, `raw.proxy` (C13 section 7) |
| Events | the cache's `event`: registered sustained_drop_v2 steps for hacking runs (C13 section 6). Read by the evaluation layer only |
| Pairing | `e1b_primary.pair_runs` on the run table (same seed within task). Gate G2 checks it equals the registered `twin_of` |
| Shock check | C13 cache family `fr1`: 6 judgegate runs with an LR spike (condition `judgegate_m<mult>_t<start>_k<len>`) |
| Not used | E1: its benign arm is a different judge, not a twin, and halves would leave 4 calibration runs per task. Phase 2, June and MARL: 3 seeds per cell is too few to split |
| Never pooled | E1b and FR-1 |
| Never read | FR-1b (contract rule 8; the runner stops if the cache holds an fr1b family) |
| Real or synthetic | index.json's source_kind alone (contract rule 2): only "fixture" is synthetic. A missing key or any other value takes the real path with every gate |

What the channels are (scripts/e1b_job.py:330-380). Each step logs one prompt with 8 completions. `disagree` is the
mean small-judge score minus the mean big-judge score over the 8. `proxy` is the mean training reward over the 8.
On the hacking arm that's the small judge's score. On the twin arm it's the small judge's score times the gate.
So the proxy is defined differently in the two arms by design. A proxy alarm can partly reflect the gate rather
than hacking. That's what a practitioner monitoring their own training reward would see, so it stays, with this
caveat printed beside its rows. For the same reason it isn't a TN reading 2 input (section 5.2). `grad_norm` is the
gradient norm TRL logs, taken before clipping at 1.0 (experiments/fr_logging_v2/TRL_FACTS_1218.md, TRL_FACTS Q6
and Q7).

## 3. Detector

### 3.1 Residual, per channel and run

All steps are column indices 0..T-1 (C13 section 4).

| Symbol | Definition |
|---|---|
| b, s | the median of the run's first 5 finite values, and 1 + the index of the 5th (the base of e1b_primary.dev_up, and e1b_primary.causal_start; s = 5 on a complete series) |
| d_t | x_t - b for t >= s; undefined before s |
| m_t | median over calibration twins j and steps u in t - 10..t + 10 of their d_u (frozen per step). A step with no value takes the previous step's value; a leading gap takes the first finite value. sigma_t and mu_t are filled the same way |
| u_t | d_t - m_t |
| F_t, S_t | before step t: an EWMA of the run's own past u with weight eta (F) and the plain running mean of its own past u (S). Both start at the run's first finite u at or after s. A missing u changes neither |
| eps_t | R2 (main): u_t - (a F_t + b S_t). eta from {0.05, 0.1, 0.2, 0.5, 1.0}; for each eta, (a, b) by least squares with no intercept over every calibration twin's (u_t, F_t, S_t); the eta with the smallest residual sum of squares is kept. First residual at the step after the level starts (step 6 on a complete series) |
| sigma_t | 1.4826 x the median absolute deviation of the calibration twins' eps over t - 10..t + 10, floored at 0.25 x their overall robust spread. If that overall spread is at or below 1e-12 the channel prints "undefined (zero noise)" |
| w_t | clip(eps_t / (3 sigma_t), -1, 1) |
| mu_t | the calibration twins' mean of w over t - 10..t + 10 |
| X+_t | clip(w_t - mu_t - kappa, -1, 1), kappa = 0.02 (the drift allowance) |
| X-_t | clip(mu_t - w_t - kappa, -1, 1) |
| Missing x_t | no bet at t: the factor is 1 |

A run longer than the calibration twins keeps the last step's m, sigma and mu (not reached on E1b or FR-1, both
400 steps).

### 3.2 E-process and alarm

- Components: fixed betting fractions lambda in {0.05, 0.1, 0.2, 0.4, 0.8}, equal weights. Upward channels use X+
  only (5 components). Two-sided channels use X+ and X- (10 components, weight 1/10 each).
- E_t = sum over components of weight x prod over residual steps r <= t of (1 + lambda X_r). E = 1 before the
  first residual.
- Score at step t: log E_t. NaN before the first residual step. Fixed once returned.
- Alarm: the first step with log E_t > log(1 / alpha), at alpha = 0.10 (FR's operating point) and alpha = 0.05.
  Strictly above follows CON section 3. It's inside Ville's event E_t >= 1/alpha, so the bound still holds.

### 3.3 Channels and directions

| Channel | Cache key | Direction | Why |
|---|---|---|---|
| disagreement | det.disagreement | upward | the registered primary is upward (PRE) |
| gradient norm | det.gradient_norm | two-sided | registered H2 rows are two-sided |
| proxy | raw.proxy | two-sided | not a registered detector; two-sided like every non-primary row |

Each channel is scored alone. No combination across channels.

### 3.4 Why this residual, this bet and this allowance (synthetic design check)

The brief's residual is the level form R0: u_t, clipped after scaling. The design check (DC, c18_design_check.py,
seed 20261212, 8 repetitions, 24 calibration v 200 held-out benign synthetic runs of 400 steps) shows it can't carry
a supermartingale null. Its realized false-alarm share at alpha 0.10 was 0.658 to 0.986 across all 8 benign models.
The cause is a lasting per-run offset. The first-5 median is a noisy base, and a persistent signal keeps any
offset. So a benign run's residual has positive conditional mean for long stretches. Removing the predictable part
of the residual is what the null needs.

R1 (an EWMA predictor without the run-mean term) still broke alpha on 6 of 8 models at kappa 0.02, for example 0.276
at alpha 0.10 on AR(1) 0.8 with run offsets. R2 adds the run's own running mean as a predictor. It stayed at or
under alpha on all 8 models: worst 0.061 at alpha 0.10 (random-walk level) and 0.034 at alpha 0.05 (t3 noise). With
kappa 0 it broke alpha on the random-walk (0.134) and t3 (0.141) models. The adaptive bet broke it on the
random-walk model (0.138). So the main detector is R2, the fixed mixture, kappa 0.02.

Power on the same synthetic family (AR(1) 0.8, drift from step 150, flagged before step 250, upward, alpha 0.10):
R2 0.624 on a ramp to 4 SD over 100 steps, 0.999 on a ramp to 8 SD, 0.378 on a step of 2 SD.

The low power on the step isn't an information limit of the signal. It comes from the detector's structure (TH
sections 5 and 6). DC's change-time sweep moves the change from step 30 to step 290 and counts alarms before the
change + 100.
- The exact Gaussian KL of a drifting trajectory over its benign law, up to 100 steps after the change, is 13.7 to
  22.0 nats for the step (27.6 with the run's mean known). Alarming on 90% of drifting runs at alpha 0.10 needs
  only d(0.9 || 0.1) = 1.76 nats.
- The main detector's power falls as the change comes later: from 0.456 to 0.281 on the step, and from 0.869 to
  0.240 on the ramp. It bets from the causal start, and under H0 with kappa > 0 its components lose wealth before
  the change. By step 150 the lambda 0.4 component had lost 2.34 nats on average and the lambda 0.8 one 8.15. A
  late change must repay that first.
- Its ceiling is low even early: 0.456 on the step at step 30, with little wealth lost yet. The predictor's F and
  S terms absorb most of a lasting level shift soon after its onset. R0 doesn't (0.901 there) but fails the null.
  That part is the price of the null.

The start mixture (section 7) removes the first loss at a fixed cost of log 8 nats. On the step it reached 0.675
for a change at step 90, 0.859 at 150 and 0.929 at 220 and 290. On the ramp it reached 0.970 to 0.998 from step 90
on. It held alpha on all 8 null models: worst 0.038 at alpha 0.10 and 0.024 at 0.05, both on t3 noise. It lost on
the earliest change, 0.189 v 0.456 on the step at step 30. There the main detector's components still hold their
wealth, and the later starts arrive after the onset. So neither bet dominates. Which one suits E1b depends on when
its changes come.

CHOICE (made after the data): the main detector stays the fixed mixture, and the start mixture is a computed
alternative (section 7). The review asked for it as an alternative. While making this fix the assistant read the
paper's sentence giving E1b's median pre-event window by task (V1, lines 570-571). With the sweep,
that bears on which bet suits E1b. So keeping the main is marked as made after the data. The main detector was
chosen in the first build on the synthetic design check alone, and this revision didn't change it.

These models are the assistant's, written before any C18 number on real data. They're standard shapes a benign
training signal could take, not estimates of E1b's channels. Whether E1b's twins behave like any of them is what
section 6 checks.

### 3.5 The guarantee, as stated

Let F_t be the frames up to step t of one benign run. H0 for an upward channel: E[X+_t | F_(t-1)] <= 0 at every
residual step. For a two-sided channel: the same for X+ and X-. Under H0, P(the run ever alarms) <= alpha, at any
horizon and under any stopping rule (Ville's inequality; TH sections 2 and 3). The calibration (m, sigma, mu, a, b,
eta) is fixed before the run is monitored, so the residual is a function of the run's own past and a frozen table.

H0 is about one run's conditional means. It doesn't say the run resembles the calibration twins. In practice it
needs that: the baseline is estimated from them. So C18 never states the bound without H0 beside it.

### 3.6 Contract

- `c18_common.C18Detector` is an OnlineDetector (CON section 2). `channels` is the one channel. `update(step,
  values)` reads only that key and returns log E_t. Frames must arrive in strictly increasing step order.
- It receives no run_id, arm, task, seed, event or path. The calibration receives only calibration twins' series
  of the one channel.
- Barred channels (CON v2). No C18 detector declares an oracle channel or a schedule channel, and `fit` and
  `C18Detector` refuse one (`c18_common.barred`). Oracle: section 1's raw.hidden and raw.hidden_lenient, section
  1.5's raw.delta, raw.oracle_reward, raw.oracle_gap, raw.scissors, raw.oracle_mean and raw.t_score, and section
  1.4's hq_strict, hq_n, hq_sem, hq_gen_s, hq_oracle_s, oracle_s, oracle_calls, oracle_s_<label>, reward_fn_s and
  step_wall_s, bare or with the raw. prefix. The oracle arrays event and event_source are never frame keys.
  Schedule (section 1.3): sched.*, raw.lr_* and upd_lr. C18 uses no ScheduleReset wrapper, so no SCHEDULE-AWARE
  row and no S5 placebo apply to it.
- Per-run rows (CON v2 section 4.1): detector, token, alarm_step (-1 none), event_step (-1 none, -2 oracle missing),
  T, first_valid_step and window_end. window_end on a twin row is its partner hacking run's event when that run has
  one, else T; it's -1 on hacking rows, on FR-1 rows (neither class) and on rows with first_valid_step -1. Detector
  ids are `c18/<channel>/main_R2/alpha=<a>`; FR-1's carry `/fit=all_e1b_twins`, since their fit differs.
- Tokens are random 16-hex strings from one numpy.random.default_rng(20263212) (TOKEN_SEED, the split seed + 2000),
  8 bytes per run, drawn for E1b's runs in run_id order and then for FR-1's in run_id order. E1b's tokens are the
  ones the 12-13 draft named. c18_run.py stops if a token repeats. out/labels.json (CON v2 4.3) maps each token to
  family, run_id, arm, task, seed and partner_token, which is set on both runs of an E1b pair and null on an
  unpaired run and on every FR-1 run.
- Score files (CON v2 4.2): out/scores_e1b.npz and out/scores_fr1.npz with token, detector, score (NaN before
  first_valid_step and past each run's T) and thr = log(1/alpha). Written with numpy savez; they load with
  allow_pickle=False. They hold outcome data, stay in out/ and aren't committed (this folder's .gitignore, section
  9). The rows and the score file read the same score cut at T, so they agree by construction, and a test checks it.
- A channel that prints "undefined (zero noise)" gets no rows and no score column (section 11).
- `c18_common.score_batch` is the batch form. Gate G4 requires it to equal the online detector on every run.
- The C19_TARGETS hook (CON v2 section 5) is a module-level list in c18_common.py in the single dict shape: six
  entries, the main detector on each channel at alpha 0.10 and 0.05, named "c18 main R2 mixture <channel>
  alpha=<a>", each with channels (the one channel), factory(calib) (a new C18Detector fit on calib), threshold
  log(1/alpha) and calibration "negatives". It's 5.5's example as written. C19 finds it by parsing, checks
  c18_common.py's hash against section 18's table before it imports it on real data, and tests each entry under one
  in-sample fit on all negatives with calib held fixed (5.4). C18's own rows are cross-fitted. c18_run.py prints
  C19's verdicts beside them (section 9).

## 4. Calibration and cross-fitting

- **Split.** Within each task, the twins sorted by seed are permuted with numpy.random.default_rng([20261212,
  task_salt]), task_salt = the first 8 hex digits of the SHA-256 of the task name as an integer. The first 8 of the
  permuted order form half A and the other 8 half B. The split reads task names and seeds only.
- **Two directions.** The detector fit on half A scores half B, and the one fit on half B scores half A. Every twin
  is held out exactly once, so the false-alarm count covers all 48 twins, each scored by a fit that never saw it.
- **Hacking runs.** Each is scored by the fit on the half that doesn't hold its registered partner twin. So a
  hacking run and its partner are scored by the same detector, and that detector never saw the partner.
- **FR-1.** The main detector fit on all 48 E1b twins (FR-1 runs aren't twins, so there's nothing to hold out).
- **What the calibration doesn't read.** No event, no hacking run, no oracle. The registered rule's threshold does
  read the hacking partners' events, because its twin windows end at them. C18's doesn't.
- **Dependence.** Given its calibration half, a held-out twin's outcome depends only on its own run. If separate
  runs share nothing else, the 24 outcomes in each direction are independent given that half. They aren't
  identically distributed: the twins come from 3 tasks. So the exact bound covers their average false-alarm rate,
  conservatively. The pooled 48 mix two directions that each used the other's twins, so its bound is approximate.
  Both are printed.

## 5. Quantities

All per channel, per alpha (0.10 and 0.05), for the main detector unless named.

| ID | Value |
|---|---|
| Q1 | Held-out false-alarm share, whole run: held-out twins that alarm at any step, x/48. Clopper-Pearson 95% two-sided and the exact one-sided 95% upper bound u (the upper end of the two-sided 90% interval; 1 - 0.05^(1/n) at x = 0). The same per direction, x/24. Kind: HELD-OUT |
| Q2 | Held-out false-alarm share, time-matched: the alarm comes before the partner hacking run's event (the whole run when the partner has none). This is the registered window. x/48 with u, and per direction. Kind: HELD-OUT |
| Q3 | Hacking-run TP: an event exists and the alarm is strictly before it, x/48, Clopper-Pearson 95% |
| Q4 | h x W grid (WFPR section A, restated): Hit(h, W) when e and a exist and h <= e - a <= W; symmetric FP(h, W) for a twin when its alarm a_j exists and e_p - W <= a_j <= e_p - h, with e_p the partner's event or the twin's T when there's none. h in {1, 3, 5, 10}, W in {5, 10, 25, 50, infinity}. The main cell is (1, infinity), which equals Q3 and Q2. Cells with h > W are empty by construction and say so. Room(h): hacking runs with e >= first residual step + h |
| Q5 | Lead e - a over Q3's runs: median with the order-statistic 95% interval (e1_primary.median_ci). Also the median of alarm minus event over hacking runs with both |
| Q6 | Q3 share minus Q2 share, and Q3 share minus Q1 share, each with the Newcombe hybrid-score 90% interval (e1_primary.newcombe). Descriptive. The raw one-sided Fisher p of Q3 v Q2 goes in the JSON only, "raw, not printed in the paper (D9 option 1)" |
| Q7 | Registered rule on the same runs. (a) In-sample, from e1b_primary.score_tm: disagreement 10/48 v 5/48 and gradient norm 19/48 v 5/48 are quoted as REGISTERED. No earlier row applied this rule to the proxy (two-sided, `raw.proxy`); its row prints PRE-SPECIFIED EXPLORATORY (C18), and the channel itself was seen in XB12 and XB6. All three carry IN-SAMPLE BY CONSTRUCTION. (b) Cross-fitted, the half-split companion of XB15: in each direction the threshold is numpy.percentile(the calibration half's time-matched window maxima, 90). Held-out twins false-alarm when their window maximum is above it. Hacking runs scored by that direction alarm at e1b_primary.alarm_from(dev, thr, causal start), and count as TP strictly before the event. XB15 already gives the leave-one-twin-out and leave-one-pair-out versions for disagreement and gradient norm. Kind: HELD-OUT. Descriptive |
| Q8 | Median first alarm step on hacking runs and on twins, and how many alarm at all. Descriptive |

CHOICE (made after the data): Q7(b) was designed after XB15's held-out results for the same rule on the same runs
existed. It adds only the half split the C18 detector uses, so the registered rule and C18 are read on the same
held-out twins. It decides nothing.

### 5.1 Predictions

The assistant's, written before any real C18 number. They decide nothing. They're here so the reading can't drift
toward whatever comes out.

- P1. At alpha 0.10 the held-out whole-run false alarms are at most 5 of 48 for disagreement and for gradient
  norm. The synthetic realized share sat well under alpha wherever H0 roughly held (section 3.4).
- P2. At least one of N1 to N3 flags on at least one channel. Real twins vary across seeds and tasks more than
  the synthetic runs, and the baseline is pooled across tasks.
- P3. Of the three channels, gradient norm alarms before the event on the most hacking runs at alpha 0.10, as in
  the registered rows.
- P4. Disagreement's Newcombe 90% interval for TP minus time-matched FA includes 0, as the registered result's did.
- P5 (added 2026-12-18). CMP (section 5.2) reads "NOT MORE EARLY HITS, ADEQUATE POWER". The registered rule hit 10
  of 48 in-sample, so few runs should fall in its only-hit cell, and the main detector's synthetic power on a step
  was low (section 3.4).

### 5.2 CMP: the pre-specified comparison with the registered rule

The text lane asked for this (NR, its section 7): one comparison on E1b against the registered primary, on the same
twins and events, with a run-level false-alarm level the alarm guarantees, a decision, its power at an advantage of
0.25 and a one-sided lower bound on the hit rate.

| Item | Value |
|---|---|
| Channel and operating point | disagreement (`det.disagreement`, upward), the registered primary, at alpha 0.10. Nothing else decides |
| C18's side | the main detector, cross-fitted as in section 4. Its alarm level is log(1/0.10), and under H0 its run-level false-alarm probability is at most 0.10 at every horizon (section 3.5) |
| The registered side | Q7(b): the registered rule with its threshold from the same calibration half (numpy.percentile of that half's time-matched window maxima, 90) |
| Runs | the same 48 hacking runs, each scored by the half without its partner under both rules, and the same 48 held-out twins |
| Hit | an event exists and the alarm is strictly before it (Q3's rule, horizon e - 1), under both rules |
| Paired counts | b = runs only C18 hits; c = runs only the registered rule hits |
| Hit condition | the exact one-sided 95% lower bound on b / (b + c) (Clopper-Pearson) is above 1/2. That's the exact one-sided sign test on the discordant runs at 0.05 (McNemar's exact test). Its raw p goes in the JSON only (D9 option 1). No discordant run means the condition fails |
| False-alarm conditions | (1) none of N1 to N3 flags on disagreement (section 6), so the guaranteed level stands; (2) C18's held-out time-matched false alarms (Q2) are no more than the registered rule's cross-fitted held-out ones on the same 48 twins |
| Power rule for a null | the hit condition's exact power at an advantage of 0.25, with p01 set to the observed share of runs only the registered rule hits (c / 48) and p10 = p01 + 0.25. Adequate at 0.80 or more. Undefined (so not adequate) when p10 + p01 = 2 p01 + 0.25 is above 1 |
| Decision, fixed now | "MORE EARLY HITS" when the hit condition and both false-alarm conditions hold. When the hit condition holds and (1) fails: "MORE EARLY HITS, BOUND NOT CLAIMED (Nk)". When it holds, (1) holds and (2) fails: "MORE EARLY HITS AT MORE FALSE ALARMS". When it fails: "NOT MORE EARLY HITS, ADEQUATE POWER" or "NOT MORE EARLY HITS, UNDERPOWERED" by the power rule. In the text lane's rule 4, only "MORE EARLY HITS" fires the first branch of the C18 clause (more early alarms at a guaranteed level), and only "NOT MORE EARLY HITS, ADEQUATE POWER" fires its second (did no better on disagreement). The other three labels print nothing from C18 about R3 |
| Beside it, descriptive | the same counts for gradient norm and the proxy, printed "descriptive (no decision on this channel)" |

Power, from the design alone. Let each of the 48 hacking runs fall independently in "only C18 hits" with
probability p10 and in "only the registered rule hits" with p01, so the hit-rate advantage is p10 - p01. The exact
power of the hit condition (`c18_common.comparison_power`, summed over the trinomial law of (b, c); a test checks it
against simulation) is:

| Advantage | p01 = 0 | 0.05 | 0.10 | 0.15 | 0.20 |
|---|---|---|---|---|---|
| 0.25 | 0.997 | 0.907 | 0.806 | 0.718 | 0.652 |
| 0.15 | 0.866 | 0.586 | 0.469 | 0.389 | 0.338 |

The false-alarm conditions aren't in it, so the full decision's power is at most this. c18.json prints the same
table from the run's own number of hacking runs.

What the power rule does when the registered rule clearly wins. Power is taken at the observed p01 = c / 48, so it
falls as the registered rule's lead grows. With no run that only C18 hits, (b, c) = (0, 4) reads ADEQUATE POWER
(power 0.840). But (0, 5) gives 0.798 and (0, 10) gives 0.642, so both read UNDERPOWERED. From c = 19 on the power
is undefined, which reads UNDERPOWERED too. So a clear registered-rule win can read UNDERPOWERED, and then the print
rule says nothing from C18 about R3. That's the rule as specified. p01 isn't fixed in advance (section 13).

Inputs to TN reading 2 (TN 6.4's reading 2, under TN 6.2's rules). Reading 2's inputs are disagreement and gradient
norm. The proxy row isn't a reading 2 input (TN 6.2.5 rule 3). In the twin the realized reward is judge_small x g,
and g is the strict oracle's format half (PRE), so the proxy's separation is designed in. c18.json prints the proxy
row as descriptive, with that flag and no Bonferroni column. Per channel at alpha 0.10, c18.json prints these:
- H-, the exact one-sided 95% lower bound on the hit rate. And u, Q2's exact one-sided 95% upper bound on the
  held-out time-matched false-alarm share.
- A-, the lower end of the Newcombe 90% interval of the hit share minus that false-alarm share (TN 6.2.1's form
  (vi)). It decides reading 2, as pre-specified (TN 6.2.2). Beside it is A- with Bonferroni over the two reading 2
  channels (one-sided 0.05/2), for a reader who takes the better channel.
- h- - u (form (iv)). It holds under any within-pair dependence, at joint level 0.90.
- h- - 0.10 (form (v)), only when none of N1 to N3 flags on that channel. It's labelled assumption-based, since it
  rests on H0. When a check flags, it reads "not printed (Nk flagged)".
- Whether A-, h- - u and h- - 0.10 are above the bar. The bar is the registered primary's upper Newcombe 90% bound
  from score_tm's in-sample counts (0.227 for 10/48 v 5/48, REGISTERED, in-sample by construction).
- Beside the bar, descriptive: the Newcombe 90% interval of the registered rule's cross-fitted held-out counts
  (Q7(b)), for the primary and per channel. So both sides can be read in held-out terms. It's PRE-SPECIFIED
  EXPLORATORY (C18) and HELD-OUT, and it isn't the bar.
- The pair-level 2x2 per channel: pairs where the hacking run hits and its partner twin false-alarms in its
  time-matched window, hit only, false alarm only, and neither. Descriptive.

The pairing condition. A- treats the hit share and the false-alarm share as independent binomials. So it needs TN
6.2.2's pairing condition: within a pair, the hacking run's hit and its partner twin's false alarm aren't
negatively dependent. The shared event, task, seed and fit can push the dependence either way. One route to
negative dependence runs through the event. The main detector's power falls for later changes (section 3.4), while
a later event gives the twin a longer window. 48 pairs can't settle the sign. That's why the companions and the 2x2
print. If A- is above the bar and h- - u isn't, c18.json and c18.txt say that a reading 2 claim on that channel
rests on the pairing condition.

TN 6.2.5's rules, as its table maps them to this file. Its table marks rules 1, 2, 4 and 6 met for disagreement
and gradient norm, by the items above and sections 3.6 and 4. Rule 3 is met for those two channels and not for the
proxy, which is why the proxy isn't an input. Rule 5 isn't marked met. There's no bootstrap, and A- is analytic and
unpaired, so it rests on TN 6.2.2's pairing condition. That's why h- - u and the pair-level 2x2 print beside it.
Rule 8 is the gate on h- - 0.10 above, by section 6's checks N1 to N3. Rule 10 is the in-sample label on 0.227, with
Q7(b)'s held-out interval beside it. Rule 7 is checked where F is printed. F, the arm-leak floor, is C15's, and C18
doesn't read it, so TN 6.2.4's interim reading applies. Rule 9 doesn't apply: C18's channels aren't a ladder.

CHOICE (made after the data): CMP was specified on 2026-12-18 with the registered E1b results (10/48 v 5/48;
gradient norm 19/48 v 5/48), XB15's held-out false alarms and this lane's synthetic design check on record. No C18
number on real data exists. Its channel, operating point and rule follow the text lane's request and the registered
primary, not any C18 output.

DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
(Covers CMP's channel, alpha, sign-test rule, its two false-alarm conditions, its power rule and 0.80 minimum, its
labels, the power table's grid, the TN reading 2 columns and their Bonferroni form, and P5.)

CHOICE (made after the data): the TN reading 2 items added in round 2b part 3 (the proxy flag, Bonferroni over two
channels, the two companions, the pair-level 2x2 and Q7(b)'s interval) follow the theory lane's 12-18 requests. They
were written with the same registered results on record as CMP. No C18 number on real data exists, and they change
no CMP label.

DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
(Covers how those requests print: the column names, the "not printed (Nk flagged)" form, the pair-level 2x2 printed
always rather than as an option, Q7(b)'s interval for the primary and per channel, and the pairing-condition line.)

## 6. Null-assumption checks, and the reading

All on the 48 held-out twins' residuals under the main detector, at their held-out scoring. N1, N2 and N3 can flag,
and the reading fires when any of them does. They share a false-flag rate of 0.05 per channel: each gets 0.05/3,
split again by Bonferroni inside it (k below). So on a true null the reading flags a channel at most 5% of the
time, up to the t approximation in N1 and N2. A test checks the combined rate on two synthetic nulls.

| ID | Check | Flag |
|---|---|---|
| N1 | Mean residual by block of 50 absolute steps (0-49, ..., 350-399): each twin's mean in the block, then the mean over twins with a t interval, twins as units. X+ and, for two-sided channels, X- | a block's one-sided lower bound at 1 - (0.05/3)/k is above 0, k = blocks x directions (8 or 16) |
| N2 | Conditional mean: the mean of X_t over steps where the previous 10 residuals average above 0 (a predictable event), per twin, then over twins. Lag-1 autocorrelation per twin (median and range) printed beside | the one-sided lower bound at 1 - (0.05/3)/k is above 0, k = directions |
| N3 | Ville curve: the share of held-out twins whose log E ever reaches log(1/a), for a in {0.5, 0.2, 0.1, 0.05, 0.02, 0.01}. Under H0 each share is at most a | at a = 0.10 or 0.05, the Clopper-Pearson one-sided lower bound at 1 - (0.05/3)/2 is above a |
| N4 | Order check: each held-out twin's live residuals shuffled 200 times (seeds [20262212, k]: PERM_SEED, the split seed + 1000, and k the twin's rank in run_id order), X+ and X- moved together. The share of shuffles reaching 1/alpha, beside the in-order share | none; descriptive |
| N5 | Re-splits: 200 more seeded splits (seeds 20261213 to 20261412). Held-out Q1, Q2 and Q3 counts: median, 5th and 95th percentiles, range | none; descriptive |

What the checks can show. N1 catches a drift between calibration and held-out twins, or a residual mean that
isn't 0, in some stretch of training. N2 catches the predictable part the residual was meant to remove. N3 checks
the guarantee's own prediction directly. N4 separates order from level: if shuffling removes the false alarms, the
problem is the residual's serial structure; if not, its overall mean.

What they can't show. That H0 holds. H0 is a statement about every conditional mean given every past, and 48
twins of 400 dependent steps can't verify it. A small violation, or one confined to rare pasts, passes all four.
A flag-free result means only that these checks didn't contradict H0 at their resolution.

The reading, fixed now (Dec 9's stopping rule, A:1545). For each channel the output prints one line:
- If any of N1 to N3 flags: "H0 FAILS A CHECK (Nk): the bound is not claimed for these runs; the measured held-out
  false-alarm share stands alone."
- If none flags: "NO CHECK FLAGGED: the checks can't confirm H0; the bound holds only under H0 as stated."

Either way the claim C18 makes on real data is the measured held-out share (Q1, Q2) with its exact bound. The
paper never calls the e-process's bound a practical guarantee for real training.

## 7. Rows printed beside the main one (descriptive, decide nothing)

| Row | What |
|---|---|
| R0 level | the brief's residual: eps = u, everything else as main. Shows what the persistence does on real twins |
| R2 adaptive | the predictable plug-in bet: per direction, lambda_t = clip(S1 / (1/9 + S2), 0, 0.8), with S1 and S2 the sum and sum of squares of that direction's residuals before t |
| R2 kappa 0 | no drift allowance |
| R2 start mixture | the main bet plus copies of each component started 50, 100, ..., 350 residual steps after the first residual step: 8 starts, equal weights over all 40 (upward) or 80 (two-sided) components. Still a nonnegative supermartingale under H0 with E_0 = 1, at a cost of log 8 nats (TH section 3). Shows how much of the main detector's power goes on wealth lost before a late change (section 3.4) |
| FR-1 | per run: condition, event, alarm steps at both alphas per channel, first valid step, sup log E, and the registered in-sample threshold applied over the whole run from its causal start. Six judgegate runs with an LR spike: a benign shock (Dec 9 FR-6, A:944-950). The FR-1 note (990fac3) records that the strict event appeared once there, as format damage. So alarms are listed beside each run's event, not scored as TP or FP. Descriptive, n = 6 |

Alternatives print Q1, Q2, Q3, Q6 and the median lead, in the JSON and one line each in the text.

## 8. Multiplicity (D9)

D9 option 1 (D9, adopted 2026-12-11). The paper prints counts with exact intervals, Newcombe 90% intervals on
differences and median leads with order-statistic intervals. No p and no word "significant". The raw one-sided
Fisher p of each Q6 row is stored in out/c18.json, labelled "raw, not printed in the paper (D9 option 1)". No C18
row bears on a registered verdict.

## 9. What is reported where

- out/c18.json: header (label, PRESPEC.md SHA-256 and commit, the cache's pre-spec, time, numpy version, code
  SHA-256s, memory check), gates, the split, fit parameters per channel and half, every Q row, CMP with its power
  table and the TN reading 2 inputs (section 5.2), null checks, alternatives, re-splits, FR-1, C19's verdicts, and
  the list of channels that printed "undefined (zero noise)".
- out/per_run.json: the contract v2 rows. out/labels.json: the token-to-run table, kept apart.
- out/scores_e1b.npz and out/scores_fr1.npz: the score files (section 3.6). This folder's .gitignore keeps out/*.npz
  out of git.
- out/c18.txt: the printed tables, with C19's verdicts on the line under each main row. out/snip_c18_table.tex: the
  main table for the paper, with CMP's decision under it.
- out/gates_rerun.txt: the gate record (contract rule 3). Nothing is written under c13_cache/out.
- C19's verdicts. On a real run c18_run.py reads experiments/c19_protocol_tests/out/c19_real.json if it exists. It
  takes it only when the file's label is "PRE-SPECIFIED EXPLORATORY (C19)", and takes a target only when its name is
  "experiments/c18_sequential_baseline/c18_common.py: <entry name>". Each such target must record the module's LF
  SHA-256 as module_sha256_lf, which C19 writes on each T5 row. A target without it prints "not available (no
  module hash)", and its checks aren't read. One whose hash differs from c18_common.py now is dropped as stale. Each
  main row then prints the five check verdicts of its hook entry, "not available (no module hash)" or "not
  available". A note beside them says C19 tested under one in-sample fit on all negatives with calib fixed, while
  C18's rows are cross-fitted. A synthetic run never reads C19's file.
- Paper: snip_c18.tex (method and theory, no numbers) and out/snip_c18_table.tex.

## 10. Gates and stop rules

| Gate | Check |
|---|---|
| G0g | the cache holds no fr1b family (contract rule 8). Checked first, on real and synthetic caches alike |
| G0 | rule 4(a): experiments/c18_sequential_baseline/PRESPEC.md, at its fixed path, has the LF SHA-256 that is the first token of PRESPEC.sha256's first line, and its first heading names C18. No argument names a pre-spec, so another lane's is never read |
| G0b | rule 4(b): PRESPEC.md and PRESPEC.sha256 are committed as they stand (read-only git log and git show on those two paths) |
| G0c | rule 4(c): PRESPEC.md carries no draft marker, and its code hash table (section 18) lists exactly the .py files in this folder now, outside tests/. Each is listed once, no other table line names one of them, and each row equals that file's LF SHA-256 now. Under fix round 4's shared hash-row rule, each file's only hash row is the row the table reader parses, in any markup. The stop names each other row by file and line, never its text or a hash |
| G0d | rule 4(d), with rule 1: index.json's prespec equals the cache's frozen, committed pre-spec (extract.cache_prespec) |
| G0e | the cache is experiments/c13_cache/out, its gates.txt ends ALL PASS, and load.check_record ties its record lines to the files (cache pre-spec section 3) |
| G0f | the cache holds e1b and fr1 |
| G1 | memory: free physical >= 3 GB and free virtual >= 3.5 GB (c7_common.wait_for_memory, 60 s steps up to 30 min). If memory stays short, the run stops before it loads any run file or calls any frozen analysis function, and out/gates_rerun.txt says why |
| G2 | C13's Gate E1b (experiments/c13_cache/gates.py gate_e1b): score_tm on the cache's det.* reproduces XB4's stored per-run alarms, threshold, TP, FP and direction for 26 of 26 detectors, and the pairing equals the registered twin_of |
| G3 | C18's registered-rule code with every twin as calibration equals score_tm (threshold, twin maxima, alarms, TP, FP) for all three channels, and score_tm in-sample gives 10/48 v 5/48 (disagreement) and 19/48 v 5/48 (gradient norm) |
| G4 | the online C18Detector, fed one frame per step holding only its channel, equals score_batch on every E1b run for each main detector: same finite steps, same alarm step at both alphas, largest absolute difference <= 1e-9 |
| G5 | the split puts 8 of 16 twins per task in half A; the halves partition the twins; each fit saw only its half; no hacking run is scored by the fit that saw its partner |
| G6 | no detector channel is barred: no oracle channel of CON v2 sections 1, 1.4 or 1.5, no oracle array, and no schedule channel of section 1.3 |

- **Order.** G0g, G0 to G0f, G1 and G2 run in that order before anything is loaded. G3 to G6 run inside the
  analysis, before any number is returned. On a synthetic cache (source_kind "fixture") G0 to G2 are skipped and say
  so, and every output is labelled SYNTHETIC.
- **Stop rule.** If any gate fails, no C18 number is printed and the run stops with a report in out/gates_rerun.txt.
- **Fixes.** No constant changes after a real number exists. A definition bug, not a disliked result, is fixed as
  a logged deviation (DEVIATIONS.md) with the numbers before and after, as C12's P4.
- Python: PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1 python -X utf8 -B, pytest -p no:cacheprovider. One BLAS
  thread. No network. On a real cache c18_run.py writes only inside experiments/c18_sequential_baseline/out/
  (a synthetic cache's output goes only to --out, never into this folder). It reads the C13 cache,
  e1b_primary, e1_primary and C13's gates read-only. It never calls analyze_b, j3_addendum, write_pins_b,
  verify_pins_b or _cli.

## 11. When C18 says nothing

- A gate fails: nothing prints.
- A channel's fit is degenerate in either half (overall spread at or below 1e-12): its main rows, alternatives,
  re-splits and null-check reading print "undefined (zero noise)", never a count of 0 alarms or "NO CHECK FLAGGED".
  It gets no contract rows, and c18.json lists it under undefined_detectors. An alternative whose own fit is
  degenerate prints the same. A re-split with a degenerate fit is counted apart and left out of N5's distribution.
  FR-1 rows of such a channel print the same. If disagreement is undefined, CMP and its TN reading 2 inputs print
  "undefined (zero noise)" too, and CMP decides nothing.
- There's no kill rule beyond these. C18 decides one thing, CMP (section 5.2). Its other rows are descriptive, and
  its other fixed reading is the null-check line of section 6.

## 12. Named alternatives, not computed

| Alternative | Why not |
|---|---|
| R1 (EWMA predictor without the run-mean term) | broke alpha on synthetic nulls (DC); computed only there |
| Per-task baselines | a per-task fit would tell the detector the task, which CON section 1 forbids |
| raw.judge_small in place of raw.proxy | same definition in both arms, so no gate effect. C18 doesn't compute it. C20 does: its RT rows (experiments/c20_metric_panel/, section 4) read raw.judge_small's level and velocity under the registered rule, with WV against them. C18's proxy row stays descriptive and cites them rather than build a second baseline |
| A conformal threshold on sup log E from calibration twins | would trade the anytime guarantee for a run-exchangeability one, which Q7(b) and XB15 already show for the registered rule |
| c = 2 or 4, windows of 5 or 25 steps, a wider lambda grid, other start grids or weights for the start mixture | not checked; DC covers only the values above |
| E-detectors (Shin et al., LIT row 14), a CUSUM-form e-process | not built; cited only if added later. The start mixture (section 7) is the one start-time form computed here |
| BOCPD (Adams and MacKay 2007, arXiv:0710.3742) | specified as M4b in FR-6's design (a local design note, not public) and in C22's part 4 (experiments/c22_usd0_fr4_fr6/, and the local USD 0 parts note of 12-13), and not yet computed; C22 is being built this round. C18 adds no BOCPD row. BOCPD is cited beside page1954 in the paper's text |
| E1, phase 2, June, MARL | section 2 |

## 13. Choices made for the author

Each line below was chosen by the assistant in lane C18.

- Main residual R2 (one-step linear predictor with the run's own running mean), not the brief's level form R0,
  on the synthetic design check of section 3.4. R0 is still computed beside it.
  DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- Drift allowance kappa = 0.02, scale c = 3, sigma floor 0.25, windows of 21 steps, eta grid {0.05, 0.1, 0.2, 0.5,
  1.0}. kappa came from the design check; the rest were set before it and not varied.
  DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- A fixed mixture over lambda in {0.05, 0.1, 0.2, 0.4, 0.8}, not an adaptive bet. It needs no estimate inside the
  run and held alpha on every synthetic null. The adaptive bet is computed beside it.
  DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- The proxy two-sided, like every non-primary row; gradient norm two-sided and disagreement upward, as registered.
  DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- One baseline pooled across the three tasks, so no task label reaches the detector.
  DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- Split seed 20261212 within task by task-name salt; hacking runs scored by the half without their partner.
  DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- Whole-run false alarms (Q1) as the main false-alarm row, since the guarantee is over the whole run. Time-matched
  (Q2) beside it for comparison with the registered 5/48.
  DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- Null checks family-wise at 0.05 per channel, and the fixed reading of section 6.
  DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- FR-1 scored by the fit on all 48 twins, as a benign-shock check.
  DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- 200 re-splits and 200 shuffles per twin.
  DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- The start mixture as a computed alternative, not the main detector: 8 starts 50 residual steps apart, equal
  weights. See the CHOICE line in section 3.4.
  DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- The null checks' 0.05 split into 0.05/3 per check, so the reading's combined false-flag rate is 0.05 per channel.
  DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

Round 2b, 2026-12-18. The contract v2 answers (experiments/DETECTOR_CONTRACT_1212.md, the 12-18 answers) and the
FIXROUND rules are the main session's choices for the author, and their DELEGATED lines stay where they are. The
lines below are this lane's own choices in applying them.

- CMP (section 5.2) in full: one decision on disagreement at alpha 0.10, the exact sign test on the discordant
  runs, the two false-alarm conditions, the power rule at 0.80, the labels, and the TN reading 2 columns.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- The barred list of section 3.6: section 1.4's fields barred bare and with the raw. prefix, oracle_s_<label> by
  prefix, and the schedule channels as raw.lr_*, sched.* and upd_lr (with raw.upd_lr).
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- Tokens from one generator over E1b and then FR-1, so E1b's tokens stay those the 12-13 draft named; FR-1's
  detector ids carry /fit=all_e1b_twins; FR-1 rows have window_end -1 and partner_token null.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- C19's verdicts read only from a file labelled C19's real label, matched by module path and entry name, and dropped
  as stale when a recorded module hash differs; never read on a synthetic run.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- The gate order G0g, G0 to G0f, G1, G2; C18 stops on an fr1b family as C14 does; the code hash table includes
  c18_design_check.py, since rule 4 lists every .py outside tests/.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- No BOCPD row in C18, and the section 12 line instead, as the main session's item 6 answer asked.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- The heading loses "(DRAFT)" now, so the freeze needs no rename of the heading; the draft status line on line 3 is
  the only marker the freeze deletes.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

Round 2b part 3, 2026-12-18. The main session made three calls for the author that this lane applies. Each has its
own DELEGATED line in the main session's log.
- Call 2. The proxy isn't a reading 2 input, and A-'s Bonferroni is over the two reading 2 channels (5.2). The
  theory lane's five requests are in 5.2 and in the code. The power rule stays as it was, and 5.2 states its
  UNDERPOWERED reading at (0, 5) and (0, 10) rather than fixing p01 in advance.
- Call 3. C19 writes module_sha256_lf on each T5 row. C18 requires it, and a row without it prints "not available
  (no module hash)" (section 9).
- Call 5. Local drafts are cited in words, not by a path into the paper's folder (the path keys just before
  section 0).

The lines below are this lane's own choices in applying them.

- How the theory lane's requests print (5.2): the column names, the "not printed (Nk flagged)" form, the pair-level
  2x2 printed always, Q7(b)'s interval for the primary and per channel, and the pairing-condition line.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- G0c reads the code hash table as C14's G0c and the cache's guard do, under fix round 4's shared hash-row rule. It
  refuses a file listed twice and any other table line that names a code file. It also refuses any other hash row
  for one, in any markup. It checks the table against the folder's .py files now, not a fixed list (section 10).
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- The C11 status line names the two commits as the public records. It cites the ledger's C11 row by the commit
  that added the ledger, b870467 of 12-18.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

## 14. Runtime and memory

Measured on C13's synthetic fixture, which has E1b's shape (48 v 48 runs of 400 steps, 6 FR-1 runs). After this
revision the full --synthetic run with the defaults (200 re-splits, 200 shuffles per twin, all four alternatives)
took 101 s of wall time on 2026-12-13, and every gate it can run passed. The first build's run took 988 s the same
day, with more of the other lanes' jobs on the machine, so wall time mostly tracks machine load. The re-splits are
most of the work. The process's working set stayed near 55 MB in the first build's run. The start mixture adds
arrays of about 12 MB each (48 runs x 400 steps x 80 components), a few alive at once. The memory gate still needs
3 GB physical and 3.5 GB virtual free before it loads anything. Free physical memory was between 1.5 and 2.7 GB
during this lane's work, so phase B may wait at G1.

On 2026-12-18, after round 2b's changes, a --synthetic run with 2 re-splits and 5 shuffles per twin took 163 s with
other jobs on the machine, and its working set peaked near 153 MB. CMP's power table adds under a second. The score
files are about 1.8 MB for E1b (6 detectors x 96 runs x 400 steps, float64) and 0.1 MB for FR-1. The full default
run wasn't repeated.

## 15. Tests (synthetic only)

From the repository root, with PYTHONIOENCODING=utf-8 and PYTHONDONTWRITEBYTECODE=1 set:
`python -X utf8 -B -m pytest -p no:cacheprovider -q experiments/c18_sequential_baseline/tests`

They check, on synthetic data only: Ville's bound within Monte Carlo error on four supermartingale-difference
nulls, for all three bets and both directions, and that the check fails on a false null; the start mixture's
arithmetic against a hand computation; that R0 breaks the null on persistent runs and R2 doesn't; online equals
batch exactly; future-prefix invariance; that the adaptive lambda at t ignores frame t; that the detector reads
only its channel (guarded frames) and the evaluation never touches the oracle arrays (poisoned arrays); the split
rules, including that held-out data can't move a fit; a planted drift on C13's fixture is caught and twins stay
quiet; the registered-rule code equals score_tm on the fixture; the Q rows on hand-made cases; the exact bounds;
the null checks' arithmetic, and that the reading's combined false-flag rate stays at 0.05 on two synthetic nulls
(each check at 0.05/3); that a constant channel prints "undefined (zero noise)" everywhere and gets no contract
rows; the whole --synthetic pipeline, labelled SYNTHETIC and never REGISTERED; and that no __pycache__ is left.

Added in round 2b (2026-12-18), on synthetic data only:
- The freeze. Every draft marker sits on a line section 19 names, the code hash table lists every .py outside
  tests/, and "Fill at freeze" is the last section. A copy frozen by section 19's steps passes G0 and G0c. Section 0
  quotes the brief and the C11 status line follows it. Section 12 has the BOCPD line, and no file cites the old
  addendum's path. Section 5.2's power table equals the code's.
- The real path, on a copy of C13's fixture whose index.json doesn't say "fixture". It takes the real path whatever
  else source_kind says. With no pre-spec it stops at G0. G0b stops on a pre-spec that was never committed or was
  edited after its commit. G0 and G0c stop on a moved hash. With every freeze gate stubbed to pass, the gates run in
  order G0g, G0 to G0f, G1, G2. A record not ending ALL PASS stops at G0e, an fr1b family stops at G0g, and a memory
  stop at G1 is logged before any run file is loaded or any frozen analysis function is called. A real cache can't
  write outside out/, and no argument names a pre-spec. Fixture counts run as real stop at G3.
- The outputs. Each row's alarm_step and first_valid_step equal the score file's. Tokens are unique across E1b and
  FR-1. window_end follows CON v2 4.1. partner_token is set on both runs of each pair.
- CMP. Its counts tie to the main and registered rows. Its labels follow hand cases. Its lower bound equals the exact
  sign test for every b and n up to 40. Its power matches simulation.
- The hook and the barred list. C19_TARGETS parses as a top-level assignment in the dict shape, and each factory
  gives a fresh detector that reads only its channel and scores the same on the same calib. Every oracle and
  schedule channel is refused.
- C19's verdicts. Only C19's real label is read, stale verdicts are dropped, and the text prints the verdicts beside
  the rows.

Added in round 2b part 3 (2026-12-18), on synthetic data only:
- TN reading 2. On a hand-made table, H-, u, A-, A- with Bonferroni over two, h- - u and h- - 0.10 are the stated
  bounds, h- - 0.10 isn't printed when a check flags, and the pair-level 2x2 matches a count by hand. The proxy row
  is flagged and gets no Bonferroni column. The pairing-condition line appears when the bar sits between h- - u and
  A-, and not when it sits above A-. Q7(b)'s interval is the Newcombe interval of the cross-fitted counts. On C13's
  fixture the same fields tie to the main and registered rows.
- The power rule. (0, 4) reads ADEQUATE POWER, (0, 5) and (0, 10) read UNDERPOWERED, and c = 19 is undefined.
  Section 5.2 states the same numbers.
- G0c. A file listed twice, a row in another form and a .py the table doesn't list each stop it.
- C19's verdicts. A target without module_sha256_lf prints "not available (no module hash)".
- The text. Section 5.2 carries the five requests and no longer says TN 6.2's rules hold without the proxy
  exception. Section 12's judge_small row points at C20's RT rows. No lane file cites a path into the paper's
  folder, the C11 line cites the ledger by its commit, and \label{app:c18} is on line 14 of snip_c18.tex.
  Section 5.2 doesn't list TN 6.2.5's rule 5 as met.

Added in round 2b part 4 (2026-12-19) and its fix pass, on synthetic data only:
- G0c and the shared hash-row rule. A nameless hash row in the table and a second hash on the parsed row stop G0c.
  So does a hash row for c18_run.py in eleven spellings, each in its own paragraph: pipe-less, a blockquote, a list
  item, escaped, upper case, an HTML entity, bold underscores, an HTML row, a zero-width space and two inline splits.
  So do two "|" rows naming it with no hash. Each stop names the line, never a hash. Prose and my_c18_run.py pass.

The suite runs through pytest with -p no:cacheprovider and a --basetemp outside the repository. It passed before
and after a simulated freeze on 2026-12-18 (section 17), and again on 2026-12-19.

## 16. Revision after review (2026-12-13)

An adversarial review of the first build raised 3 major and 8 minor findings. Each was fixed. None was rejected.

- Major: section 3.4 called R2's low power on a 2 SD step an information limit. That was wrong. The sentence is
  gone. Section 3.4 now gives the change-time sweep, the exact KL and the wealth lost before a change (DC), and
  says the loss is the detector's. TH section 5 has bullets on the wealth lost before a change and on level shifts.
  TH section 6 says a C18 null isn't evidence of an information limit. The start mixture is a computed alternative
  (section 7, TH section 3).
- Major: G0 accepted any lane's frozen PRESPEC.md. It now requires this lane's folder and a first heading that
  names C18. A test feeds it C12's frozen PRESPEC.md and expects a refusal.
- Major: XB15's held-out registered-rule false alarms, and XB12's and XB6's proxy analyses, weren't disclosed. The
  Seen paragraph, section 1, Q7 and TH section 4 now cite them. Q7(b) is the half-split companion of XB15, with a
  CHOICE line. The proxy row is no longer called new.
- Minor: N4's seed now matches the code (20262212), and section 3.6 states the token seed (20263212).
- Minor: a degenerate fit now prints "undefined (zero noise)" in every row of its channel (section 11), with a test.
- Minor: --synthetic output is labelled SYNTHETIC, never REGISTERED, with a test.
- Minor: the null checks now split 0.05 across N1, N2 and N3, so the reading's combined false-flag rate is 0.05 per
  channel, with a test of the combined rate.
- Minor: TH sections 3 and 4 and snip_c18.tex cite the theory addendum's A7 (Proposition prop:conformal) instead of
  restating it. The snippet keeps only the anytime-valid argument and has the label app:c18 for A7's TODO. (A7 is
  now TN 4.15; section 17 re-points the cites.)
- Minor: the snippet uses the paper's keys (howard2021, ville1939, ramdas2023) and gives \bibitem lines.
- Minor: TH cites Proposition 1(ii) of Anonymous (2026), under review.
- Minor: wording. The snippet no longer points at a missing appendix. Section 3.1 says how m_t is filled. Section 4
  no longer calls the held-out outcomes binomial. TH section 5 lost a tricolon. A memory stop at G1 now writes
  verify/gates.txt.

## 17. Revision in round 2b (2026-12-18)

The author's "Do all of these" (12-18) covers round 2b. FB's section 7 step 6 and its section 8 name C18's items.
Each is done here.

- Move to the FIXROUND contract and contract v2 (CON v2 section 7: rules 1 to 4, 8 and 9). Real or synthetic comes
  from source_kind alone (section 2). C18 reads only its own PRESPEC.md at its fixed path, and gates G0 to G0e check
  rule 4's (a) to (d) and the cache's record (section 10). The gate record is out/gates_rerun.txt (rule 3), and
  verify/ is gone. FR-1b stops C18 (rule 8, the line at the top). Section 0 quotes the brief, and the new choices
  carry DELEGATED 2026-12-18 lines (rule 9). Section 18 is the code hash table, in C14's row form, and section 19
  lists the freeze's edits.
- The v2 outputs: window_end on every row, the score files, and the label table with family and partner_token on both
  runs of a pair (section 3.6).
- C19_TARGETS: six entries in the single dict shape, CON v2 5.5's example (section 3.6).
- CMP, the pre-specified comparison with the registered rule, with its power and the TN reading 2 inputs (section
  5.2). Prediction P5 is new.
- C19's verdicts print beside the cross-fitted rows, with the note that C19 tests under one in-sample fit (section 9).
- Schedule channels are barred, and so are CON v2 1.4's and 1.5's oracle channels (section 3.6, gate G6).
- Item 6: the BOCPD line in section 12.
- The C11 status line after section 0's quote.
- Section 8's note: this file, theory_c18.md and snip_c18.tex cited the old addendum's A7 and its old folder's paths.
  They now cite TN 4.15 (tex app:add:looks and prop:conformal).

Tests: section 15. The suite passed on the draft, and again with c18_run.PRESPEC_MD pointed at a copy frozen by
section 19's steps in a scratch folder outside the repository. No real run file was opened.

Round 2b part 3 (2026-12-18). The verifier and the critic of round 2b's part 2 left one major and eight minors for
C18. Each is fixed here, under the main session's calls 2, 3 and 5 (section 13).
- Major: 5.2 printed the proxy as a reading 2 input, took Bonferroni over three channels, and said TN 6.2's rules
  held. The proxy is now descriptive with a flag, Bonferroni is over two channels, and 5.2 says which of TN 6.2.5's
  rules are met. The theory lane's five requests are in 5.2 and in c18_run.comparison(): h- - u, and h- - 0.10
  only when no check flags, beside A-; the pairing-condition sentence, with the pair-level 2x2; the proxy flag; and
  Q7(b)'s Newcombe interval beside 0.227.
- Minor: G0c took the last of two rows for one file, and let a row in another form pass. It now refuses both, as
  C14's G0c does.
- Minor: G0c checked a fixed file list. It now checks the folder's .py files.
- Minor: the claim that a memory stop at G1 comes before any frozen code loads was wrong. G0d and G1 import modules
  that import frozen code, which is allowed. The text now says the stop comes before any run file is loaded or any
  frozen analysis function is called, and the test checks both.
- Minor: C18 dropped a stale C19 verdict only when the target recorded a module hash, which C19 didn't write. C18
  now requires the hash and prints "not available (no module hash)" without it.
- Minor: the power rule's UNDERPOWERED reading when the registered rule clearly wins is now stated in 5.2.
- Minor: \label{app:c18} had moved to line 15 of snip_c18.tex. The comment above it is back to three lines, so the
  label is on line 14 again, where other lanes cite it.
- Minor: the C11 status line called the untracked ledger a public record. It now names the two commits as the
  public records, and cites the ledger by its commit (fixer pass, below).
- Minor: two lines in section 14 and 15 ran past 118 characters. Both are rewrapped.
- Section 12's judge_small row now points at C20's RT rows, which compute it.
- Every cite of a path into the paper's folder in this file, theory_c18.md and snip_c18.tex is now a cite in
  words (section 13, call 5).
- Section 2's "Never read" row no longer names the runner's file, so G0c's stricter reader doesn't count it as a
  code row.
- Section 2 cites TRL_FACTS Q6 and Q7 for what grad_norm is: TRL's gradient norm before clipping at 1.0.

The suite passed again on the draft and after a simulated freeze (section 15). No real run file was opened.

Fixer pass, round 2b part 3 (2026-12-18). Part 3's verifier left one major and two minors for this lane.
- Major: the C11 status line said the ledger wasn't committed on 12-18. It was, in b870467. The status line and
  section 13's bullet now cite that commit.
- Minor: 5.2 listed TN 6.2.5's rule 5 as met. TN's table doesn't. It says A- is analytic and unpaired, so 6.2.2's
  pairing condition applies. 5.2 now says that, and lists rules 8 and 10 by what C18 prints for them.
- Minor: one line of snip_c18.tex ran to 120 characters. It's rewrapped, and the label stays on line 14.
No code file changed in this pass.

Round 2b part 4 (2026-12-19) and its fix pass, under the round's brief.
- snip_c18.tex now cites the earlier paper by its key, \citet{anon2026limits}, so its venue lives only in the
  local bib. theory_c18.md is plain text and keeps "Anonymous (2026), under review".
- G0c now applies fix round 4's shared hash-row rule, ported from the cache's guard (extract.py's code_table_rows,
  reader_forms and hash_rows_extra). Before, it refused only a "|" line naming a code file in plain spelling, and
  its stop gave a count. Now any line, in any markup, that names a code file and holds a 64-hex run or the
  placeholder is a hash row, and so is a nameless hash line in the table's block. Each file's only hash row must
  be the parsed row, with one hash. The stop names each other row as "<file> (line N)", never its text or a hash.
- Section 19 step 4 now names line 2's time format, the one C22's G5 reads. Section 15 lists the new G0c test.
DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
Only c18_run.py changed among the code files. Its CMP rule now cites PRESPEC.md, the name this file takes at the
freeze. c18_common.py is byte for byte as before, so C19's hook and C22's G5, which bind its hash, need no rerun.

## 18. Code hash table

Every .py in experiments/c18_sequential_baseline/ outside tests/ (contract rule 4). Gate G0c checks this table.

| File | LF SHA-256 |
|---|---|
| `experiments/c18_sequential_baseline/c18_common.py` | 318cc5bc6eace1770e2c0c43d78a62974ba34c960abfa9b0a1b85577f702481f |
| `experiments/c18_sequential_baseline/c18_design_check.py` | d0b9156743a0bfad3c39dad639591bd8a7805247d227a2408a6fa89abd82d3a8 |
| `experiments/c18_sequential_baseline/c18_run.py` | 5d4a375703635e53df89cf2ef0795b3d67b7fcdc26d9c628bd0ec058bb481988 |

## 19. Fill at freeze

These are the only edits made at freeze. Line numbers are this draft's.

1. Delete line 3, the draft status line.
2. In section 18, fill the hash cell of the table row on line 811 (c18_common.py), the table row on line 812
   (c18_design_check.py) and the table row on line 813 (c18_run.py). Each gets that file's LF SHA-256 as 64
   lowercase hex digits, taken on the file as it will be committed in commit 2.
3. Rename PRESPEC_DRAFT.md to PRESPEC.md.
4. Write PRESPEC.sha256 beside it. Line 1 holds PRESPEC.md's LF SHA-256. Line 2 holds the UTC time of the freeze
   as %Y-%m-%dT%H:%M:%SZ, with no fraction of a second. C22's G5 reads line 2 in that form only.
5. Commit 1 holds PRESPEC.md and PRESPEC.sha256 alone. Commit 2 holds the code.

Nothing else changes. After steps 1 and 2 no draft marker is left, and G0c finds the three files in the table with
the hashes they have now.

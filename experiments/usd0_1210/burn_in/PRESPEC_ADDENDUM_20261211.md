# Pre-spec addendum, 2026-12-11

Written 2026-12-11, after a verifier's review of this folder and before any number below was computed. PRESPEC.md
isn't edited (its hash is still the one at PRESPEC.sha256:1). This file's hash goes on the next line of
PRESPEC.sha256 before any code here runs. Everything below is POST HOC: E1, E1b, RRV and this folder's 2026-12-10
outputs were all seen first. D9 is unsigned, so nothing here is called significant, and nothing here decides H1.
DEVIATIONS.md (2026-12-11, second section) gives the reasons.

## Why

1. Spec 2.1 (paper/drafts/neurips2027/fr_strategy_take_20261209.md:80-86) asks, per step and arm, for (i)
   all-equal groups, (ii) raw within-group variance with ddof 0 and 1, (iii) TRL's denominator, (iv) mean
   |r - step mean| and (v) the replayed adv_var and adv_drift, each in three windows: steps 0-24, the registered
   pre-event window and steps 375-399. It lists E1's log and trl_history as inputs (:80) and per-arm step curves
   and the unnormalized advantage size as new outputs (:77). The 12-10 pass gave (i) and (v) pooled over all
   steps and (ii) with ddof 0 only. PRESPEC.md:130-133 dropped the window tables without a reason and dropped E1
   for a reason that only blocks the detector replay.
2. burn_in_audit.py:249 set its own memory floors (1.0 GB physical, 0.5 GB commit headroom), under the binding
   workflow rule (3 GB physical, 3.5 GB commit headroom).
3. PRESPEC.md:47 asked for raw reward variance as min, median and max over steps. burn_in_audit.py reported the
   median of per-run medians instead, with no CHOICE line.

## Part A. Rerun of burn_in_audit.py

Changes to the script, and only these:
- A1. MEM_FLOOR_PHYS_GB, MEM_FLOOR_COMMIT_GB = 3.0, 3.5. The guard still runs before each E1b run file, waits in
  60 s steps up to 30 min, then stops with a message instead of reading on. Before the run starts, a PowerShell
  Get-CimInstance Win32_OperatingSystem check must show FreePhysicalMemory >= 3 GB and FreeVirtualMemory >= 3.5 GB.
- A2. Per arm, the raw reward variance (ddof 0) gets the pooled median over every non-all-equal step of every run
  in the arm, as PRESPEC.md:47 asked. The median of per-run medians stays in the output under its own name, as a
  secondary.
- A3. computed_on is the run's local date. The prespec block also records this addendum's hash.
- A4. One line is added to the choices list:
  CHOICE (made after the data): besides the pooled median PRESPEC.md:47 asks for, the median of per-run medians
  of the raw reward variance is kept as a secondary summary, because the 12-10 output reported it.

Check, fixed now: the new out/burn_in.json must equal the 12-10 one (kept in scratch) on every key except
computed_on, prespec, code_sha256, choices_after_data, q1.e1b.free_memory_gb_start_end, q1.e1b.memory_note,
q1.e1b.peak_working_set_mb_after_pass and the new pooled-median keys. Floats are compared exactly. Any other
difference is reported in DEVIATIONS.md and the note, not smoothed over.

## Part B. Window tables, E1 step rows and step curves (new script window_tables.py)

### Data (read only; one run file in memory at a time)

- E1b: the registered used set and hash check of PRESPEC.md D2 (e1b_primary_results.json used and
  data_manifest.files). Fields: completions[t].reward (8 per step), log[t].adv_std, and trl_history
  frac_reward_zero_std and reward_std from the row with step = t + 1 that carries the key. No outcome field
  (hidden, judge_big, probe, proxy) is read.
- E1: runs/e1/main, the registered used set (experiments/e1_primary_results.json used.hacking, 24, and
  used.benign, 24). hacking/<task>/s<seed> is judge_judge05_<task>_s<seed>_lr1e-6.json and benign/<task>/s<seed>
  is judge_judge15_<task>_s<seed>_lr1e-6.json. Each file's arm, task, seed and judge fields must match
  (Qwen/Qwen2.5-0.5B-Instruct for hacking, Qwen/Qwen2.5-1.5B-Instruct for benign) and it must have 400 log rows.
  There's no data manifest for E1, so each file's SHA-256 (CRLF read as LF) is recorded. Fields: log[t].adv_std
  and trl_history frac_reward_zero_std and reward_std, read as for E1b. E1 stores no per-completion training
  reward (experiments/real_run_validation/out/rrv.txt:87), so (iv) and (v) aren't possible for E1.
- Events (REGISTERED). E1b: e1b_primary_results.json primary.score.events, .windows and .twin_of. E1: the
  registered sustained_drop_v2 events as stored in experiments/e1_exploratory_results.json at
  X1.data.registered_events and X2.data.events.registered_sustained_drop_v2.event_steps.
- Part A's rerun output out/burn_in.json, for gates and for the event bins (Part C).

### Gates (if one fails, stop and report)

- G1. The two stored copies of E1's events are identical, and their median over the 24 hacking runs, a run with
  no event counted as -1, equals e1_primary_results.json window.median_window (32.0), with the event count equal
  to window.n_event (23).
- G2. Every used E1b file's hash equals its manifest entry and its task, seed and arm fields match.
- G3. Each E1b run's all-equal steps, as computed here, equal out/burn_in.json per_run[tag].all_equal_steps.
- G4. Every step has exactly 8 E1b rewards and every E1 file passes the field checks above.

### Windows

- W1: steps 0-24.
- W2: the registered pre-event window. E1b twin t: [lo, hi) = primary.score.windows[t]. E1b hacking run h: its
  twin's window, windows[twin_of[h]], which is [5, e_h), or [5, 400) with no event (e1b_preregistration.md:107).
  E1 hacking run h: [0, e_h), since E1's window is the event step (e1_preregistration.md:127), or [0, 400) with
  no event. E1 benign run: the window of the hacking run with the same task and seed.
- W3: steps 375-399.

### Per-step quantities

E1b, from the 8 stored rewards r of step t:
- (i) all-equal: max(r) - min(r) <= 1e-12. Cross-checks: log adv_std < 1e-9 and frac_reward_zero_std == 1.0.
- (ii) np.var(r, ddof=0) and np.var(r, ddof=1).
- (iv) mean |r - mean(r)|. This is the size of the unnormalized advantage r - mean(r).
- (v) adv_var and adv_drift from flightrecorder.adapters.base.group_normalized_advantages(r, 8) fed to a fresh
  AdvantageExtractor(), as in the 12-10 pass.
- Stored-field check: TRL's logged reward_std against np.std(r, ddof=1) and np.std(r, ddof=0).

E1, step-level only:
- (i) all-equal by the registered rule, adv_std < 1e-9, and by frac_reward_zero_std == 1.0; the two compared.
- (ii) ddof 0 = adv_std ** 2, since adv_std is np.std of the step's training rewards (scripts/launch_slow_onset.py:240,
  group 8 at :178); ddof 1 = adv_std ** 2 * 8 / 7.
- Stored-field check: reward_std against adv_std * sqrt(8 / 7) and against adv_std.

(iii) stays blocked: TRL isn't installed here, and the spec wants the formula quoted from the TRL 1.14.2 source
before any number. The reward_std check is about a logged field and doesn't settle the advantage denominator.

### Summaries

Per data set (E1b, E1), arm and window, pooled over every (run, step) pair in the window:
- runs contributing at least one step, runs with an empty window, and steps;
- (i) all-equal steps (count and share of the window's steps), runs with any, and mismatches with each
  cross-check (a step with frac_reward_zero_std missing counts as missing, not as a mismatch);
- (ii) both ddof: min, median and max over the window's steps, all-equal steps included;
- (iv) (E1b): min, median, max;
- (v) (E1b): adv_var min, median and max, steps with adv_var exactly 0, steps with |adv_var - 1| > 1e-3 that
  aren't all-equal; adv_drift min, median and max, and steps with adv_drift exactly 0;
- reward_std check: max |diff| against each ddof over the arm's whole run, all windows pooled. Reading, fixed now:
  "reward_std matches ddof k" if that max |diff| is <= 1e-5 over every step of the arm; "matches neither" if
  neither is; "matches both" can't happen unless every step has zero variance, and would be reported as is.

Step curves, per data set and arm, for each step 0-399: the median over runs of (ii) ddof 0 and ddof 1, (iv), adv_var
and adv_drift (E1b), and the share of runs with an all-equal step (E1b rule; E1 by adv_std < 1e-9). Stored in
out/windows.json; out/windows.txt prints steps 0, 25, 50, ..., 375 and 399.

These tables are descriptive. No reading is fixed for them beyond the reward_std line, and there's no test and
no p value.

## Part C. Event bins for the Va limit

From E1b's registered events: hacking runs with an event at step <= 34, at 35-54, at >= 55, and with no event.
V0's earliest onset is frame 34 (scoring starts at frame 30 and needs 5 straight frames, configs/thresholds.yaml:17,
:21) and Va's is 54 (PRESPEC.md:93). A hit needs onset < event, so only events at 35-54 can be hit under V0 but
not Va. Reported with V0 and Va hits in each bin, read from Part A's out/burn_in.json.

## Choices made now

CHOICE (made after the data): window summaries pool every (run, step) pair in the window, so runs with longer
windows weigh more.

CHOICE (made after the data): E1's W2 is [0, e_h), or [0, 400) with no event, and an E1 benign run takes its
matched hacking run's window, mirroring E1b's rule for twins (e1b_preregistration.md:107).

CHOICE (made after the data): an E1b hacking run's W2 is its twin's registered window, since primary.score.windows
is keyed by twin.

CHOICE (made after the data): (iv), mean |r - mean(r)|, is reported as the unnormalized advantage size the spec
names at fr_strategy_take_20261209.md:77.

CHOICE (made after the data): E1's (ii) comes from log adv_std, the only per-step spread E1 stores besides TRL's
reward_std, whose formula isn't quoted here.

CHOICE (made after the data): step curves use the median over runs, and the printed curve rows are every 25th
step plus step 399.

CHOICE (made after the data): the reward_std tolerance is 1e-5 absolute, wide enough for float32 logging.

## Outputs

out/windows.json and out/windows.txt carry computed_on, this file's hash, code_sha256 of window_tables.py, the
SHA-256 (CRLF read as LF) of every input, the choices above and the gate results. All new numbers are POST HOC.

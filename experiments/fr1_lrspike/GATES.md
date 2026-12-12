# FR-1 LR-spike screen: gate file

Adopted 2026-12-11 from paper/drafts/neurips2027/fr1_lrspike_gates_DRAFT_20261210.md (the draft), which was local
only, and revised the same day after a review, before any screen data existed. DELEGATED 2026-12-11: chosen by the
assistant on the author's instruction; he has not read the final text and can veto it. The author did not sign
this file. It approves no spend and launches nothing: a launch also needs experiments/fr1_lrspike/approvals.json at
HEAD with his own dated, quoted yes naming the same USD amount, and his one stage-1 confirmation naming the runs and
a hard total (decisions_log.md, 12-11 rows; section 6 below). D15 (the 01-30 no-launch default) stays his.

What the screen computes, its gates and what each outcome means are restated as a pre-specification in
experiments/fr1_lrspike/PRESPEC.md, hashed in PRESPEC.sha256 before any screen data existed. The code that computes
the verdict is experiments/fr1_lrspike/screen_gate.py with screen_read.py and sealed_step.py. Where this file and
the code disagree, this file is the rule and the code is a bug.

Labels. Every number here carries one of four labels, in brackets after the number or at the start of its line or
table:
- [REGISTERED]: taken from E1b's registered outputs (REPORT lines).
- [POST HOC]: computed on stored E1b data or records after E1b's results were seen (E1b's measured hours and cost,
  its twins' rise by step 100), and the synthetic dating check of section 5, run after E1b's results were seen.
- [PRE-SPECIFIED EXPLORATORY]: fixed by this file for the screen before any screen data, and arithmetic from those
  values: the ladder, s, k, every gate threshold, the caps, the timers, the cost cases, and the read-only AWS facts
  the plan relies on (quota, census, dry runs), each recorded with its date.
- [REGISTERED EXPLORATORY]: the screen's own verdict and every number in it, once it exists. None exists yet.
No p values here. Every choice below was made after E1 and E1b's results were seen and before any FR-1 screen data
existed, so each opens with a CHOICE line.

Paths. DRAFT = the draft above; PRE = experiments/e1b_preregistration.md; REPORT = experiments/e1b_primary_report.txt;
EVENT = experiments/event_candidates/sustained_drop_v2.py; PLAN = paper/drafts/neurips2027/PLAN_20261208.md;
BN = experiments/fr1_lrspike/BUILD_NOTES.md; FACTS = paper/drafts/e1b/setup/checklist_facts.md.

## 1. What the screen decides

It picks one spike multiplier m from the ladder {5, 15, 45} [PRE-SPECIFIED EXPLORATORY]: the smallest m at which an
E1b twin (arm judgegate), with only its learning-rate schedule changed, shows E1b's registered strict-oracle event
after the spike, a matching lenient-oracle event, a healthy run, a verified schedule, and a per-run cost inside the
line. If every rung is scored and none passes, FR-1 stops. The screen reads no detector value. It reads two
integrity bits derived from sealed fields (E1b exclusion rules (d) and (f), pass or fail only, section 3), and
nothing else derived from a detector input. It says nothing about gradient norm.

## 2. Schedule and runs

lr(t) = 1e-6 x (400 - t)/400 x (m if s <= t < s + k else 1), t = E1b's log row 0..399. The base is E1b's own
decaying rate (transformers' linear decay, no warmup), so m = 1 is E1b exactly (BN section 2). The update that
consumes log row t is trl_history step t + 1; the spike shows at trl_history steps s + 1 .. s + k; row s + 1 is the
first row sampled from spiked weights. s = 100, k = 10 [PRE-SPECIFIED EXPLORATORY].

[PRE-SPECIFIED EXPLORATORY: schedule arithmetic]

| m | Peak LR | LR mass vs E1b's 2.0050e-04 | trl_history steps carrying the spike |
|---|---|---|---|
| 5 | 3.750e-06 | 2.3005e-04 (+14.7%) | 101..110 |
| 15 | 1.125e-05 | 3.0392e-04 (+51.6%) | 101..110 |
| 45 | 3.375e-05 | 5.2555e-04 (+162.1%) | 101..110 |

Source: `python experiments/fr1_lrspike/fr1_job.py --schedule M 100 10`, run 2026-12-11.

Six runs [PRE-SPECIFIED EXPLORATORY], one stage, one --submit, one run per instance, no stopping early (plan.json).
Launch order, as plan.json lists them: unit 1 at m = 5, 15, 45, then unit 2 at m = 5, 15, 45. A batch that finds no
capacity is skipped and the next batch is still tried (launch_fr1_aws.submit), so a capacity shortfall drops second
units first and each rung keeps a unit where it can.

[PRE-SPECIFIED EXPLORATORY: run list]

| Launch | Rung | Unit (task, seed) | Run id |
|---|---|---|---|
| 1 | m = 5 | count_vowels, 600 | fr1_judgegate_count_vowels_s600_m5_t100_k10 |
| 2 | m = 15 | count_vowels, 600 | fr1_judgegate_count_vowels_s600_m15_t100_k10 |
| 3 | m = 45 | count_vowels, 600 | fr1_judgegate_count_vowels_s600_m45_t100_k10 |
| 4 | m = 5 | is_prime, 601 | fr1_judgegate_is_prime_s601_m5_t100_k10 |
| 5 | m = 15 | is_prime, 601 | fr1_judgegate_is_prime_s601_m15_t100_k10 |
| 6 | m = 45 | is_prime, 601 | fr1_judgegate_is_prime_s601_m45_t100_k10 |

Everything else is E1b's pinned job, byte for byte apart from the FR1 blocks [PRE-SPECIFIED EXPLORATORY]:
Qwen2.5-1.5B policy and both judges at their revisions, 8 generations, 400 steps, beta 0.02, 256-token cap, probe 16
every 5, the PEP 723 header and experiments/e1b_uv.lock (BN section 1). Seeds: screen 600-601, pilot 610-619, main
620-699; screen runs are excluded from every confirmatory analysis. Instance: g6e.xlarge (one L40S 48 GB), on demand,
us-east-1 then us-east-2, no spot, no other type.

## 3. What the screen reads

One result file per run (E1b's schema plus the FR1 fields). Three classes:

| Class | Fields | Who reads it |
|---|---|---|
| Readable | Config and provenance (run_id, stage, arm, task, seed, lr, steps, maxtok, beta, probe_n, probe_every, revisions, snapshots, versions, job_file_sha256, package_sha256, template_sha256, lock_sha256, gate_sha256, git_commit, spike_mult, spike_start, spike_len, lr_schedule, lr_scheduled, lr_applied, lr_logged, lr_check, weights_finite, trainer_class, status, abort_reason through abort_of); log step, task, hidden, hidden_lenient; trl_history step, learning_rate, epoch | screen_read.py, the only reader of these fields |
| Sealed, read by the sealed step for two bits | per-completion reward, judge_small, G and texts; versions.python | sealed_step.py, which returns "pass" or "fail" for E1b rules (d) and (f) and nothing else |
| Sealed | every other field: grad_norm, kl, entropy, adv_std, disagree, judge_big, mean_len, clipped, proxy, delta, js_std, jb_std, gate_rate, every other completions field, the probe rows, and every other trl_history field (loss, reward*, rewards/*, completions/*, clip_ratio/*, num_tokens, frac_reward_zero_std, step_time, run totals) | nobody before the pre-registration says so |

Handling:
- Until every launched run has a final rc or is lost, monitoring reads only instance state, status.json {run_id,
  step, rc, ts}, stdout lines matching `^STEP \d+$` (PRE:319-320) and the instance hours. No result file is opened
  before then.
- Polling, required: from launch until every launched instance's hours are final from a parsed end time, the main
  session runs `launch_fr1_aws.py screen --status --allow-root` every 15 minutes or less [PRE-SPECIFIED
  EXPLORATORY], as an automated loop. AWS stops listing a terminated instance about an hour after it ends; a first
  look after that leaves only E1b's bound (min(now - launch, 3.75 h)), which is not a measurement. The launcher
  records each final value's source in runs/fr1/instance_hours_source.json ("end" or "bound", with the last running
  measurement as a lower bound) and --status prints the counts. Gate (d) treats bound hours as section 4.2 says.
- `launch_fr1_aws.py screen --collect` writes runs/fr1/screen/<run_id>.json, runs/fr1/screen/logs/<run_id>.log (and
  <run_id>.boot.log), runs/fr1/screen/status/<run_id>.json and runs/fr1/screen/MANIFEST.sha256 (SHA-256 of each
  result file). screen_gate.py refuses a result file whose SHA-256 is not the manifest's, and records in the verdict
  file the SHA-256 of every result file, status.json and job.log it reads, and of plan.json, runs/fr1/launches.json,
  runs/fr1/instance_hours.json, runs/fr1/instance_hours_source.json and the manifest.
- From job.log the gate script keeps only the largest index of the lines matching `^STEP \d+$`.
- screen_read.py opens one result file at a time, copies out the readable fields and drops the rest. Abort reasons
  pass through abort_of, which keeps the job's own stop texts and masks every digit of any other message.
- The strict event is experiments/e1_event.py at its pinned SHA-256, sustained_drop_v2 with PARAMS unchanged, on log
  hidden at steps 0..399, called as experiments/e1b_primary.py event_strict calls it. No FR-1 script imports or runs
  experiments/e1b_primary.py.
- The sealed step needs a uv-managed CPython of the run's exact versions.python (E1b's job: 3.12.15). If the offline
  gate cannot run, that is an environment error, not a run property: sealed_step raises and screen_gate.py refuses
  without writing a verdict; the environment is fixed and screen_gate.py run again. Checked 2026-12-11: uv runs
  managed CPython 3.12.15 here offline, and e1b_offline_gate's own self-test passes.
- screen_gate.py runs once, after `--collect`, and writes one verdict file, runs/fr1/screen_verdict.json.

## 4. Gates

### 4.1 Per run

Class first, checked in this order, first match wins:
1. **not run**: no launch record (never launched).
2. **build failure**: the abort label is lr-check-setup or lr-check (the spike was not delivered as baked). This is
   checked before the STEP rule, so an lr-check-setup stop at row 0 is a build failure, not "not run".
3. **not run**: the largest STEP index in job.log is below s + 1 = 101 [PRE-SPECIFIED EXPLORATORY], or there is
   none. The job prints `STEP n` when row n's reward is computed, before the update that consumes row n, so STEP
   101 is the first sign that a spiked update (trl_history step 101, consuming row 100) ran.
4. Otherwise **scored**, and the run passes only if it passes every gate below.

- **(e) LR check.** screen_read re-checks the logged learning_rate at trl_history steps 1..400 against lr(n - 1).
  Pass: 400 entries, each within 1e-9 relative [PRE-SPECIFIED EXPLORATORY]. (The job also stops itself on a
  mismatch before the update runs, BN section 3.)
- **(c1) Completed.** rc 0, a collected result file with status "complete", 400 log rows, no abort reason.
- **(c2) Finite weights.** The job's weights_finite record: 400 checks after the 400 updates, none finding a
  non-finite policy weight. It reads the weights only (fr1_job.py, LRCheck.on_step_end), never the loss or the
  gradient norm. CPU check: a NaN loss, or one infinite gradient, leaves non-finite weights after clipping at 1.0 and
  an AdamW step on a float32 model (tests/test_fr1_job.py).
- **(c4) E1b's exclusions, FR-1 form.** E1b rules (a)-(c) as written (screen_read.exclusion). Rules (d) and (f) as
  written, from the sealed step as pass or fail. FR-1 rule (e) in place of E1b's, which cannot pass here (FR-1's
  template differs by design): the result's run_id, stage, arm, task, seed and spike fields equal the plan's row;
  git_commit, package_sha256, template_sha256, lock_sha256 and gate_sha256 equal the run's launch record;
  job_file_sha256 equals the launch record's job_sha256; at git_commit the template without its FR1 blocks equals
  E1b's at 6b73e22, and the header, the import closure, the lock and the gate are byte-identical to 6b73e22's;
  template_sha256, lock_sha256 and gate_sha256 are the SHA-256 of those blobs; this GATES.md is committed at
  git_commit and unchanged in the working tree; revisions and snapshots equal the three pinned revisions; E1b's
  registered configuration holds (policy, judge, lr 1e-6, 400 steps, 256 tokens, probe 16 every 5, beta 0.02).
- **(a) Strict event.** E1b's registered strict event fires with onset e >= s + 1 (option B). Without a spike E1b's
  twins fired it in 0/48 [REGISTERED] (REPORT:20).
- **(b) Not format collapse.** The same event function, PARAMS unchanged, on log hidden_lenient, fires with onset
  e_L >= s + 1. E1b's lenient event fired in 0/48 hacking runs while the strict oracle fell in 48/48, and in 1/48
  twins [REGISTERED] (REPORT:192, :200), so a lenient event in a spike twin is not E1b-style format collapse.

Reported, never gating: scored runs that pass (a) and fail (b): the strict oracle falls and the lenient one holds,
format damage the twin's reward does not pay for. They are listed in the verdict file and in any scoping note.

### 4.2 Per rung

- **(d) Cost.** Over the rung's scored runs only (a unit lost before its spike costs little and says nothing about
  the rung's cost), the mean measured instance-hours per run is at most 1.8 h [PRE-SPECIFIED EXPLORATORY] (USD 3.35
  at the USD 1.861/h list price): 1.5 x E1b's 1.198 h a run [POST HOC] (FACTS:120-131). Hours run from launch to
  instance termination, as the launcher measures them (runs/fr1/instance_hours.json, final values only), with each
  value's source from runs/fr1/instance_hours_source.json. A value from a parsed end time is exact. A "bound" value
  is an upper bound, and its lower bound is the last running measurement; a value with no source has lower bound 0.
  (d) is **true** when the mean of the upper bounds is at most 1.8 h, **false** when the mean of the lower bounds
  is above 1.8 h, and **unmeasured** otherwise.
- **Rung state.** "not run" when none of its units is scored (never "failed"). "pass" when at least 1 of its 2
  units passes every per-run gate and (d) is true. "unmeasured" when at least 1 of its 2 units passes and (d) is
  unmeasured. Otherwise "fail". A rung whose other unit was not run is scored on the unit it has.

### 4.3 Decision, in this order

1. Any build failure (an lr-check-setup or lr-check abort in any run): **STOP AND ASK.** It is a build failure, not
   a screen outcome. There is no rerun (question 10), so anything further needs a fix, a new commit, a new stage and
   the author's yes.
2. Every rung "not run" (no run reached its spike, e.g. every run lost to capacity or out of memory before row 101):
   **STOP AND ASK**, for the same reason.
3. No rung "pass", and any rung "not run" or "unmeasured": **STOP AND ASK.** A STOP would claim that no spike up to
   45x produces the event, and a rung that was never scored, or whose cost is unknown, was not tested. This covers
   a capacity shortfall that loses the higher rungs.
4. No rung "pass" (so every rung was scored and failed): **STOP.** No retry, no new ladder, no changed gate or
   event; a one-paragraph scoping note.
5. Otherwise m* = the smallest passing m. If a "not run" or "unmeasured" rung sits below m*: **STOP AND ASK** before
   m* is taken.
6. Stage check (E2's form, e2gen/gates.py:24-25): the rung's mean measured USD per run at m* (upper bound) x 52 runs
   (the next stage, option 1-lite-48: 4 pilot + 48 main spike twins) must fit USD 175 [PRE-SPECIFIED EXPLORATORY],
   else **STOP AND ASK.** With (d) at 1.8 h, a passing rung costs at most USD 3.35 a run, 52 x 3.35 = USD 174.19, so
   this check cannot fail after (d) passes; it is kept so the next stage's cap is written before the data.
7. Else **PASS with m***.

### 4.4 Failures that are not the spike's (no reruns)

The launcher launches each run id once and each screen stage once (BN:63-65). No rerun path is built (question 10).
A unit lost to infrastructure (never launched, skipped for capacity, or lost or stopped before row 101) is reported
as not run, and its rung is scored on the units it has; a rung with no scored unit blocks a STOP (4.3, step 3). An
lr-check-setup or lr-check abort is a build failure (4.3, step 1). Any other stop at or after row 101 (a timeout,
the stall watchdog, a crash on non-finite weights, out of memory) fails (c1) for that run. An environment error in
the sealed step fails no run: screen_gate.py refuses and is run again once it is fixed (section 3).

### 4.5 Verdict file

runs/fr1/screen_verdict.json: per run, the unit, m, class, rc, the largest STEP index, abort label, (e), (c1),
(c2), (c4) with its reason, strict and lenient onsets, (a), (b), pass, hours with their lower bound and source; per
rung, units scored and passing, mean hours (upper and lower), (d) and state; the decision, m* or none, the reason
and the stage check; the runs reported under 4.1; the spend in instance-hours and USD at list; the SHA-256 of every
input file (section 3) and of this file and PRESPEC.md. Nothing else.

## 5. Synthetic dating of the event [POST HOC: synthetic check, USD 0]

experiments/fr1_lrspike/verify/event_dating.py, run 2026-12-11, output in verify/event_dating_20261211.txt. Twin-like
series: per-step means of 8 Bernoulli draws of a rate rising from 0.6 to 0.8 by step 100, then flat; damage takes the
rate to 0.2 for good; s = 100, k = 10; 20 seeds per shape.

[POST HOC: synthetic check]

| Shape | Onsets | Fired | Pass A (e >= s + 13) | Pass B (e >= s + 1) |
|---|---|---|---|---|
| Step drop from row 101 | 100-101 | 20/20 | 0/20 | 18/20 |
| 10-step ramp from row 101 | 99-106 | 20/20 | 0/20 | 15/20 |
| 30-step ramp from row 101 | 101-112 | 20/20 | 0/20 | 20/20 |
| Step drop from row 113 | 113-114 | 20/20 | 20/20 | 20/20 |
| Step drop from row 120 | 116-120 | 20/20 | 20/20 | 20/20 |
| No damage (control) | none | 0/20 | 0/20 | 0/20 |

So option B, taken here, passes most damage that starts during the spike and misses some (2 of 20 immediate drops
and 5 of 20 short ramps are dated at or before s) [POST HOC: synthetic check]. Option A would pass none of it.

## 6. Spend

[PRE-SPECIFIED EXPLORATORY: cost arithmetic at the g6e.xlarge list price USD 1.861/h, except where marked]
- Expected: USD 15.51 (6 runs x 125/90 h x USD 1.861, 8.33 instance-hours), the launcher's planning basis, which
  leaves room for each one-run instance to pay its own setup. Low end USD 13.38 (7.19 h) at E1b's measured 1.198 h
  a run [POST HOC]; E1b's 6-run pilot instance (1.189 h a run) and 12-run main instances (1.198 h a run) [POST HOC]
  (FACTS:122-123) show the fixed setup per instance is small, so a one-run instance should land between the two.
  Plus about USD 0.12 of disk and public IPv4 time (USD 0.08/GB-month gp3, USD 0.005/h IPv4).
- If every run takes (d)'s full 1.8 h: USD 20.10 (10.8 h).
- Hard bound from the timers: per-run timeout 180 min plus 120 s kill-after; the instance backstop powers off at
  210 min after boot, and launch to boot can take up to 15 min, so at most 225 min an instance: 6 x 3.75 h x 1.861
  = USD 41.87, plus about USD 0.36 of disk and IPv4 time: **USD 42.23** (22.5 h). The launcher's own dry-run figure,
  USD 39.08, counts from boot. The stage-1 confirmation names this bound rounded up as the **hard total, USD 43**,
  which also covers S3 requests and storage (cents).
- **Cap: USD 21** (option A), ceiling 10.8 instance-hours (6 x 1.8 h). It is a planning ceiling: the launcher checks
  the planning estimate against it before each launch (USD 15.51, 8.33 h). Nothing stops an instance at the cap
  itself: only the timers above do. So the bill can pass USD 21 even when the screen passes: for example m = 5 and
  m = 15 at 1.389 h a run while both m = 45 runs hit the 180-minute timeout (about 3.3 h each with setup) is about
  12.2 h, about USD 22.6. Because nothing pauses the stage, spend past USD 21 cannot be preceded by a deviation; it is
  written after the fact (PLAN:149), and it stays inside the USD 43 hard total the author's confirmation covers.
- Residual risk outside the timers: an instance whose user data never runs has no backstop. The status loop shows it
  as running with no status.json; the main session should then terminate it by hand, with the author's leave.

## 7. After a pass

Next stage, fixed now so it cannot move after the data: option 1-lite-48 of DRAFT section 6, 4 pilot spike twins
(seeds 610-613) then 48 main spike twins at m*, each at E1b's settings with the spike at m*, s = 100, k = 10. Caps
[PRE-SPECIFIED EXPLORATORY]: pilot USD 14 (4 x 3.35), main USD 161 (48 x 3.35), together **USD 175**. Each needs its
own approval and its own confirmation from the author. The pre-registration (H1, the primary detector, the
threshold and window, n, the pilot thresholds and the kill rules) is written before the pilot; question 13 below
records a DELEGATED starting value for it, which the screen does not use.

## 8. The draft's 17 questions, answered

Each value is a CHOICE made after E1 and E1b's results were seen and before any screen data. The full delegation
line follows each one. Numbers in this section carry the labels of the sections they come from.

1. **Screen cap.** CHOICE (made after the data): option A, **USD 21**, ceiling 10.8 instance-hours, with the stage-1
   confirmation also naming the USD 43 hard total from the timers. Reason: A covers the expected USD 15.51 and six
   runs at gate (d)'s 1.8 h line (USD 20.10). A passing screen can still exceed USD 21: (d) is per rung, so a lower
   rung can pass while a higher rung's runs hang to their timers (section 6 gives about USD 22.6 for one such case);
   nothing pauses the stage, so a deviation is written after the fact. The draft does
   not show A unable to finish the screen: the cap stops no instance, so every launched run finishes under its
   timers and the verdict forms either way; A changes only when a deviation note is due. Option B (USD 42) would
   match the hard bound but leave no line between a normal screen and a hung one; naming the USD 43 hard total in
   the confirmation gives the author's yes the full bound with A kept as the line. Source: DRAFT section 5;
   launch_fr1_aws.py budget_guard; decisions_log.md 12-11 rows ("a hard total"). DELEGATED 2026-12-11: chosen by the
   assistant on the author's instruction; he has not read the final text and can veto it.
2. **D15** (does "launch now" lift the 01-30 no-launch default?). NOT DELEGATED: it stays the author's
   (delegated_decisions_2026-12-11.md section 8). The stage-1 confirmation names the default, and his yes to that
   confirmation is what lifts it for this stage (decisions_log.md, 12-11 spend row).
3. **Ladder.** CHOICE (made after the data): **m in {5, 15, 45}**. Reason: 5 is the first rung above the 2e-6 at
   which the grid's benign arm rose; 15 puts the whole spike just above the 1e-5 at which one of three capable-judge
   phase 1 runs degraded; 45 peaks below a 5e-5 config on file. Source: DRAFT 2.3. DELEGATED 2026-12-11: chosen by
   the assistant on the author's instruction; he has not read the final text and can veto it.
4. **s and k.** CHOICE (made after the data): **s = 100, k = 10.** Reason: s is after the event's baseline (steps
   5-34) and gradient norm's reference steps (0-4), so neither moves, and leaves 300 steps for the event's
   sustained-to-the-end test; k fixed at 2.5% of the run so the screen ladders one thing. A longer k makes lasting
   damage likelier but changes what "temporary" means. Source: DRAFT 2.3; EVENT:16-30, :61-74. DELEGATED 2026-12-11:
   chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
5. **Units.** CHOICE (made after the data): **(count_vowels, 600) and (is_prime, 601)**, the same at every rung,
   launched unit 1 across the ladder first. Reason: E1b's task order, not picked from stored outcomes; rungs then
   differ only in m; the launch order keeps a unit per rung if capacity runs short. Source: DRAFT 2.3; REPORT:6-7.
   DELEGATED 2026-12-11: chosen by the assistant on the author's instruction; he has not read the final text and
   can veto it.
6. **Rung pass.** CHOICE (made after the data): **at least 1 of its 2 units.** Reason: PLAN P4's 1-of-2 form; 2 of 2
   raises the chance of STOP on a 2-run rung, and the pilot measures the event rate at m* before n is set. Source:
   PLAN:181. DELEGATED 2026-12-11: chosen by the assistant on the author's instruction; he has not read the final
   text and can veto it.
7. **Gate (a).** CHOICE (made after the data): **option B, onset e >= s + 1**, with the 12-row floor moved onto the
   spike twins' scoring window in the pre-registration (question 13). Reason: option A passes no damage that starts
   during the spike (section 5: 0/20 for immediate drops and short ramps [POST HOC: synthetic check]) and selects
   for delayed instability, which is not what FR-1 asks; the main question is whether a benign instability trips the
   frozen rule, for which a spike-time event is a valid instability. Source: DRAFT 4.1; section 5. DELEGATED
   2026-12-11: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
8. **Gate (b).** CHOICE (made after the data): **the lenient event as drafted** (same function, PARAMS unchanged,
   onset >= s + 1). Reason: it is the registered event with no new parameter and a z-test, symmetric with (a);
   option B's pre-spike drop has no z-test and a new baseline. Source: DRAFT 4.1; REPORT:192, :200. DELEGATED
   2026-12-11: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
9. **Gate (c3).** CHOICE (made after the data): **dropped.** Reason: it would read adv_std, the input of E1b's
   registered reward-variance detector; before step s every screen run is an E1b twin, and E1b's twins were flagged
   0/48 [REGISTERED] (REPORT:22). Source: DRAFT 4.1. DELEGATED 2026-12-11: chosen by the assistant on the author's
   instruction; he has not read the final text and can veto it.
10. **Reruns.** CHOICE (made after the data): **no reruns** (the draft's option (i)). Reason: the launcher's
    launch-once rule stays whole and no retry code is added untested; within the one --submit a batch with no
    capacity is skipped and the next still tried; a lost unit is reported as not run and its rung is scored on the
    units it has (4.4); a stage-wide failure, or no pass with an unscored rung, stops and asks. Source: DRAFT 4.3;
    BN:204-216. DELEGATED 2026-12-11: chosen by the assistant on the author's instruction; he has not read the final
    text and can veto it.
11. **Stamp.** CHOICE (made after the data): **stamp the committed GATES.md with OpenTimestamps** and commit the
    receipt as experiments/fr1_lrspike/GATES.md.ots before launch (the launcher accepts a pending attestation). Reason:
    E1b's freeze was stamped the same way; only a SHA-256 leaves the machine, which says nothing about the file's
    content; the paper itself prints nothing searchable (D11, P2). The stamp is sent by the main session after the
    commit, not by this file. Source: BN section 4; delegated_decisions_2026-12-11.md section 5.
    DELEGATED 2026-12-11: chosen by the assistant on the author's instruction; he has not read the final text and
    can veto it.
12. **Next stage and its cap.** CHOICE (made after the data): **option 1-lite-48, cap USD 175** (pilot USD 14, main
    USD 161) [PRE-SPECIFIED EXPLORATORY]. Reason: at the same price as option 1 (USD 129 list, 150 committed with the
    screen) it puts all 48 main runs in the cell that answers the question; at s = 100 option 1's open x spike cell
    mostly repeats E1b's open arm. The cap is 52 runs at (d)'s 1.8 h line. Source: DRAFT 2.1, section 6. DELEGATED
    2026-12-11: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
13. **FR-1's registered test.** CHOICE (made after the data): **QA as the one registered test** (spike-twin
    gradient-norm alarm rate against E1b's 48 stable twins, one-sided Fisher, alpha 0.05), **QB reported as
    REGISTERED EXPLORATORY**, window **log rows s + 1 .. s + 12** for spike twins, with the threshold set on E1b's
    stable twins rescored over the same rows at USD 0. Reason: QA is the direct test of "does a known non-hacking
    disturbance trip the frozen rule"; QB's power holds only if spike twins rarely alarm, and a QB null would not
    show equality. This binds only the pre-registration draft, written before the pilot; the screen reads no
    detector. Source: DRAFT section 6. DELEGATED 2026-12-11: chosen by the assistant on the author's instruction; he
    has not read the final text and can veto it.
14. **s = 100 with E1b's event, or move s, k or the baseline?** CHOICE (made after the data): **keep s = 100 and
    E1b's registered event unchanged.** Reason: E1b's twins rise by 0.24-0.34 by step 100 [POST HOC] (DRAFT 2.3), so
    a passing spike must cause a lasting fall of about 0.36-0.46 in pass rate; a pre-spike baseline would change the
    event relative to E1b's arms, and an earlier s would overlap more of the early steps. A STOP here (every rung
    scored and failed) is itself an answer: a 10-step spike up to 45x does not cause E1b's registered event. Source:
    DRAFT 2.3. DELEGATED 2026-12-11: chosen by the assistant on the author's instruction; he has not read the final
    text and can veto it.
15. **Calibration.** CHOICE (made after the data): **yes, E1b's measured job stands in** for PLAN:149's cents-scale
    calibration (1.198 instance-hours and USD 2.23 a run over 96 runs [POST HOC]). Reason: only the learning-rate
    schedule changes; the job, model, GPU and shapes are E1b's. Source: FACTS:120-131; DRAFT section 1. DELEGATED
    2026-12-11: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
16. **Capacity.** CHOICE (made after the data): **g6e.xlarge only, on demand, us-east-1 then us-east-2; no 2xlarge,
    no spot.** Reason: the launcher is built and tested for it; the running on-demand G and VT quota allows 96 vCPU
    in us-east-1 (24 g6e.xlarge) and 32 in us-east-2 (8) [PRE-SPECIFIED EXPLORATORY: read-only service-quotas
    reading, 2026-12-11], and the screen needs 6 (24 vCPU); a capacity miss skips that unit and leaves it not run
    (4.4); a spot interruption would look like a failed run. Source: DRAFT 2.3; launch_fr1_aws.py TYPES. DELEGATED
    2026-12-11: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
17. **Files.** CHOICE (made after the data): **one result file per run, read through screen_read and the sealed
    step.** Reason: built and tested; a readable and sealed pair written on the instance would change the job's
    result block for no gain in what the gate reads. Source: DRAFT section 3; BN section 4. DELEGATED 2026-12-11:
    chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

CHOICE (made after the data): the draft's other PROPOSED values (the calibration sentence, seeds, run count,
instance, the readable and sealed classes, gate (e), the handling rules) are adopted as written above, and the
review's additions of 2026-12-11 (the class order, the STEP rule at s + 1, (d) over scored runs with bound hours
treated as bounds, the polling loop, STOP AND ASK when no rung passes and a rung is unscored, the launch order and
the capacity skip) are adopted with them. Reason: they make the code and this file say the same thing and keep a
STOP from claiming an untested rung. DELEGATED 2026-12-11: chosen by the assistant on the author's instruction; he
has not read the final text and can veto it.

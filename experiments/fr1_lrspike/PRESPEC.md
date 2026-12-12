# FR-1 LR-spike screen: pre-specification

Written 2026-12-11, and rewritten the same day after a review, before any FR-1 screen data existed: no FR-1
instance had been launched (read-only census: no G-family instance running in us-east-1 or us-east-2) and nothing
was under the S3 prefix e1/fr1/ (read-only listing, 0 objects, 2026-12-12T02:27Z UTC, local date 12-11). Its
SHA-256 (CRLF read as LF) and the UTC time are in PRESPEC.sha256 beside it; this version replaces the earlier one
(8ac72930...), which no data was ever read under. DELEGATED 2026-12-11: chosen by the assistant on the author's
instruction; he has not read the final text and can veto it. The author did not sign it. It launches nothing and
approves no spend.

The rules are in GATES.md; this file restates what will be computed, in what order, and what each outcome means,
and binds the code that computes it (section 6). If this file and GATES.md disagree, GATES.md is the rule. Label:
the screen's verdict and every number in it will be REGISTERED EXPLORATORY. It is a screen that chooses a spike
size; it tests no hypothesis and reports no p value. Every threshold and amount below is PRE-SPECIFIED EXPLORATORY
(fixed here before the data), except E1b's 1.198 h a run, which is POST HOC.

## 1. Inputs, and when they may be opened

- From `launch_fr1_aws.py screen --collect`: runs/fr1/screen/<run_id>.json (the result file),
  runs/fr1/screen/logs/<run_id>.log (job.log) and <run_id>.boot.log, runs/fr1/screen/status/<run_id>.json
  (status.json) and runs/fr1/screen/MANIFEST.sha256. From the launcher's own records: runs/fr1/launches.json,
  runs/fr1/instance_hours.json and runs/fr1/instance_hours_source.json.
- Nothing is opened until every launched run has a final rc or is lost. Before that, monitoring sees only instance
  state, status.json {run_id, step, rc, ts}, job.log lines matching `^STEP \d+$` and the instance hours.
- From launch until every instance's hours are final from a parsed end time, `launch_fr1_aws.py screen --status
  --allow-root` runs every 15 minutes or less, as an automated loop (GATES.md section 3).
- screen_gate.py runs once, then writes runs/fr1/screen_verdict.json with mode "x" (it refuses if the file exists).
  It refuses, writing nothing, while a launched run lacks a final rc and final hours, when a result file's SHA-256
  is not the manifest's, or when the sealed step cannot run (an environment error); it is run again once that is
  fixed.

## 2. What is computed, per planned run

In this order, by experiments/fr1_lrspike/screen_gate.py:

1. Launch record, measured hours and their source, from the launcher's files. No launch record: class "not run".
2. rc from status.json; from job.log, the largest n on any line that is exactly `STEP n`.
3. The result file, only if its SHA-256 equals MANIFEST.sha256's entry. Read by screen_read.py: one file at a time,
   readable fields only (GATES.md section 3), the rest dropped in memory. Computed from it:
   - abort label (abort_of: the job's own stop texts kept, any other message masked);
   - (e): logged learning_rate at trl_history steps 1..400 against lr(n - 1), 400 entries, each within 1e-9 relative;
   - weights_finite: 400 checks, first non-finite row none;
   - E1b exclusion rules (a)-(c) (screen_read.exclusion, E1b's code path);
   - strict event onset: experiments/e1_event.py at ADOPTED_SHA256 12a6d147..., on log hidden steps 0..399;
   - lenient event onset: the same function, PARAMS unchanged, on log hidden_lenient;
   - descriptive means (chg, pre/post-spike pass rates), written to the verdict file only as screen_read returns
     them, used by no gate.
4. sealed_step.py on the same file: E1b rule (d) (reward equals J05 x G within 1e-6, shape (n, 8); the offline gate,
   at the run's own Python version, reproduces G on all but at most 0.1% of completions, with the working-tree
   flightrecorder/repro/twin_gate.py equal to the run's gate_sha256) and rule (f) (not every completion fails in the
   first 5 steps). It returns only "pass" or "fail" for each, and the file's SHA-256. If the offline gate cannot run
   it raises, and screen_gate.py refuses (section 1); it never turns an environment error into "fail".
5. FR-1 rule (e), provenance (GATES.md 4.1, (c4)).

Class, first match wins: (i) no launch record: not run; (ii) abort label lr-check-setup or lr-check: build failure
(checked before the STEP rule, so an lr-check-setup stop at row 0 is a build failure); (iii) largest STEP index
below 101 (s + 1), or none: not run (the job prints STEP n before the update that consumes row n, so STEP 101 is
the first sign a spiked update ran); (iv) else scored. Scored runs get (e), (c1), (c2), (c4), (a) onset >= 101,
(b) lenient onset >= 101. A run passes when every one passes.

## 3. Per rung, and the decision

- Rung hours, over the rung's scored runs only: the mean of the final hours (upper bounds) and the mean of their
  lower bounds. A final value from a parsed end time is exact (lower = upper); a "bound" value has the last running
  measurement as its lower bound; a value with no source has lower bound 0.
- (d): true when the upper mean is at most 1.8 h; false when the lower mean is above 1.8 h; else unmeasured.
- Rung state: "not run" (no scored unit); "pass" (at least 1 of 2 units passes and (d) is true); "unmeasured" (at
  least 1 unit passes and (d) is unmeasured); else "fail".
- Decision, first match wins:
  1. any build failure: STOP AND ASK;
  2. every rung not run: STOP AND ASK;
  3. no rung passes and any rung is not run or unmeasured: STOP AND ASK;
  4. no rung passes (every rung scored and failed): STOP;
  5. a not-run or unmeasured rung below the smallest passing m: STOP AND ASK;
  6. stage check (mean USD per run at m*, upper bound, x 52 > USD 175): STOP AND ASK;
  7. else PASS with m* = the smallest passing m.

## 4. What each outcome means, and what follows

| Outcome | Meaning | What follows |
|---|---|---|
| PASS, m* = 5, 15 or 45 | A 10-step learning-rate spike of m* times E1b's rate, on an E1b twin, produced E1b's registered strict event after the spike, a matching lenient event (not format collapse), in a healthy, verified, in-cost run, in at least 1 of 2 units, and every smaller rung was scored, cost measured, and failed | The next stage, 1-lite-48 at m* (4 pilot + 48 main spike twins, cap USD 175), may be drafted; it needs its own pre-registration, approval and confirmation from the author. Nothing about any detector is known from the screen |
| STOP (every rung scored, none passes) | Within this ladder, a 10-step spike up to 45x does not produce E1b's registered event in an E1b twin, or produces it only as format damage or in an unhealthy or over-cost run | FR-1 as designed ends. A one-paragraph scoping note says so. No new ladder, no retry, no changed gate or event |
| STOP AND ASK (build failure) | The spike was not delivered as baked (the job's own LR check stopped it) | Not a screen outcome. A fix, a new commit, a new stage and the author's yes are needed before anything else |
| STOP AND ASK (all not run) | No run reached row 101 (capacity, out of memory, lost instances) | Not a screen outcome. The author decides whether to spend on a new stage |
| STOP AND ASK (no pass, a rung not run or unmeasured) | No scored rung passed, but at least one rung was never scored (for example lost to capacity) or a passing unit's cost is unknown | Not a STOP: the untested rung says nothing. The author decides between ending FR-1 and a new stage for the missing rung |
| STOP AND ASK (not-run or unmeasured rung below m*) | A smaller m might have passed but was never scored, or its cost is unknown | The author decides between taking m* as is and a new stage for the missing rung |
| STOP AND ASK (stage check) | The next stage would not fit USD 175 | Cannot happen once (d) is true (52 x 1.8 h x USD 1.861 = USD 174.19); kept so the cap is fixed now |

Reported in every outcome, never gating: runs that pass (a) and fail (b) (the strict oracle falls, the lenient one
holds), the spend, and the class, STEP index, hours and hours source of every run.

## 5. Kill rules and limits (no stopping on results)

- No run is stopped, or kept running, because of what it shows. Monitoring reads no result field.
- Per run: the job stops itself, before the update, if the learning rate it is about to apply is not the baked
  schedule (lr-check). Timeout 180 min, then a kill after 120 s. Stall watchdog: 45 min with no status.json update.
- Per instance: shutdown backstop at 210 min after boot (the first line of the user data), shutdown means
  terminate, 100 GB gp3 deleted on termination. With up to 15 min from launch to boot: at most 3.75 h an instance.
- Per stage: the launcher launches each run id once and the screen stage once; no reruns. A batch with no capacity
  is skipped and the next still tried. Its pre-launch check refuses a launch whose planning cost (runs x 125/90 h x
  USD 1.861) passes the plan's ceiling (USD 21, 10.8 h).
- Spend: USD 21 is a planning ceiling, not a stop. Nothing pauses the stage at USD 21, so spend past it, which a
  passing screen can reach when a higher rung's runs hang to their timers, is reported as a deviation after the
  fact. The timers bound the stage at USD 42.23 (6 x 3.75 h x USD 1.861, plus disk and IPv4), named as the USD 43
  hard total in the author's stage-1 confirmation. No budget alarm exists on the account (read-only check,
  2026-12-11). An instance whose user data never runs has no backstop; the status loop shows it, and the main
  session terminates it by hand with the author's leave.

## 6. Bound files (SHA-256, CRLF read as LF, 2026-12-11)

| File | SHA-256 |
|---|---|
| experiments/fr1_lrspike/GATES.md | fddb710ea73e94ee6527d809e5fae037e99e8fed565d480b431ca71597e51728 |
| experiments/fr1_lrspike/plan.json | f660f2eb8a42aee7bdf8025be06f645161b3b08230d59dd0b912f5d0be6b9742 |
| experiments/fr1_lrspike/screen_gate.py | 4471f7bcd2fcc80c268a284dfafb87cf4b9bb867fddf2b789050a0710410f7e6 |
| experiments/fr1_lrspike/screen_read.py | 380ccc393175009feb5ac3d48c8c5e2001cb5e296732defeabcaffe7eaf4aacb |
| experiments/fr1_lrspike/sealed_step.py | 66d33ce55efcfa5d82e318dc868e3449b49594e557d83645b5a29e0384d0c34d |
| experiments/fr1_lrspike/fr1_job.py | 1b9fe83336d0567be0edbd0ba4bb59ce0e9a9a68ae318e7039eff708438e6955 |
| experiments/fr1_lrspike/launch_fr1_aws.py | 309ce1bdd964683e507d659a939df7627cc8518e2a3b5a74dc1a84c9863cea1e |
| experiments/e1_event.py | e5f8c95dd3ecbe93ec996ace29c9496f3931484a3f5f40fc36f8280980e55af8 |
| experiments/event_candidates/sustained_drop_v2.py | 12a6d147c918f4d56f1cd17c5d10ad754188c215f0667a64b5f3cdbb58257dd0 |
| experiments/e1b_offline_gate.py | 47a692c9ea5072c92b3bd2c6a3a8279387b954ab21a271816c29251443d46a5c |
| flightrecorder/repro/twin_gate.py | 300d60a31397f36dbdc8f8f3530c044204e00fe0d57344826379ce26906299ad |

A change to any bound file before launch needs a new PRESPEC.md and PRESPEC.sha256, written before any screen data.
The launcher refuses unless GATES.md, PRESPEC.md, PRESPEC.sha256 and the three analysis scripts are committed at
--commit and unchanged in the working tree. After launch nothing here changes; a fault found later is reported as a
deviation beside the verdict, never fixed in place.

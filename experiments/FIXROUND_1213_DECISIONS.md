# Fix round 2026-12-13: answers to the verify pass's author questions

The verify pass asked these questions. Each answer was chosen by the assistant on the author's instruction and
carries the line below. The author can veto any of them before his lane freezes. When a lane writes one of these
choices into its pre-spec, it copies the line with it.

DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

C13 is the exception. Q1 there touches the abstract, so C13 doesn't freeze until the author answers it.

## cache

- Q1. A dedicated experiments/c13_cache/PRESPEC.md authorizes extraction (contract rule 1). C15's G1(a) checks that
  hash.
- Q2. No E1 REG derivative series. Label the e1 det.* fields as C3's PROPOSED causal forms everywhere, Gate E1
  included. Don't call them "E1's own rule" or "registered".
- Q3. Label E1's hacking events by their source. If e1_primary_results.json holds per-run events, copy them from
  there, check them against e1b_design/power/e1_inputs.json, and label them "registered (E1 primary results)".
  If it doesn't, keep the copy from e1_inputs.json, label it "copied from e1b_design/power/e1_inputs.json, committed
  with the DRAFT E1b pre-registration, checked against event_strict recomputed", and don't call it registered.

## c13

- Q1 (waits for the author before C13 freezes). The registered Newcombe rule decides, as the paper says at
  neurips_v1.tex:503-504. That matches the author's 2026-12-13 decision: "Keep it in the abstract, name both
  tests". The exact fixed-FP test and the exact both-binomial test are both reported beside every row.
  - No C13 verdict changes the abstract sentence by itself. A row where the tests disagree goes to the author as an
    open item.
  - The "is dropped" mapping is removed.
  - The seen p 0.086 prints with a "seen, POST HOC" flag.
- Q2. Use the recommended definition: power at an overall TPR - FPR of 0.25 when only the can-hit runs can hit. Keep
  the old quantity as a named descriptor, "each can-hit run lifted by 0.25".
- Q3. Keep the E1 test-score rows as descriptive only, labelled C3 PROPOSED, with no section 9 reading.
- Q4. Yes. D2b uses eligible E1b pairs only, D2b on E1 is dropped, and the claim is stated as conditional on the
  pairs left out.
- Q5. Superseded by contract rule 1: the cache's own pre-spec.
- Q6. Accept the disclosure wording in 1.3, and fix the fixture so its E1 primary row is synthetic. The slip is also
  logged in the decisions log.
- Q7. A whole-run digest match between two seeds of one family counts as a logging-bug signature, not as one run
  stored twice.

## c14

- Q1. A commit, as G0b already needs. An OTS stamp of PRESPEC.sha256 may be added beside it, but the commit is what
  the gate checks.
- Q2. Keep the current rule: G19 stops the whole run, and the next step goes through DEVIATIONS.md.
- Q3. Yes. Every code file is hashed in the pre-spec (contract rule 4) and committed after it.
- Q4. Count per seed: 2 units, not 6. A spike-window alarm counts only if the run hadn't already alarmed before the
  spike window. Recompute the null and the multiplicity sums on that basis.
- Q5. Count LS and XS over time-matched windows, like the registered FP, so the early-warning reading compares like
  exposure.
- Q6. Accept the 0.2 margin, the floors (5, 5, 3), the 0.5 share and the 0.25 gap.
- Q7. Accept that scope, and state it in the pre-spec: on E1b each detector can read only no separation,
  instability-linked, or not estimable.
- Q8. Yes. Score fr1 runs at E1b's registered thresholds and pool those with an event into legit degrading. Report
  them on their own row as well.
- Q9. Use E1b's rule with benign runs in the twins' place, as C12 chose.
- Q10 and Q11. Check these from code, read-only: FR-1's job code for strict_onset and lenient_onset, and E1's
  launcher for per-step completion logging. Write the answer with file:line in the pre-spec. Where code can't settle
  it, the gate stays fail-closed and the pre-spec says so.
- Q12. Through a dated amendment (C14b), frozen after FR-1b's pre-spec and before any FR-1b supply-stage data exist
  (contract rule 8).
- Q13. Keep the 0.75 "dominates" level, descriptive only.
- Q14. Yes (contract rule 9).
- Also restore the early-event split. Report events at step 5 to 35 on their own row, and don't let the headline
  "within 10 steps" lean on them.

## c15

- Q1. Keep E1's L0 as raw.judge_small alone, labelled as a one-channel L0 that can't be compared with E1b's.
- Q2. Accept running C15 as a one-sided search for large precursors, at about 2.5 CPU hours. The pre-spec states the
  MDE, and a NONE reads "underpowered" wherever the power line says so.
- Q3. Use the time-matched alternative: pseudo units are only pairs not yet collapsed at the pseudo point.
  - Add calibration cells for the two liberal cases the verifier built: a gap-closing change after the event, and
    events at step 5.
  - Rewrite sections 4 and 13 to match.
- Q4. Accept minP.
- Q5. Keep 1.5 SD for "powered" and the 0.5 lower bound for "moved".
  - Any bottleneck wording needs the hack-minus-partner within difference.
  - Remove the sentence about registered detectors. C15 doesn't check alarms.
- Q6. Yes. A phase-B stop through DEVIATIONS.md is acceptable if either layout is off.
- Q7. Superseded by contract rule 3: lane-specific gate records.
- Q8. Time-only rows and the C row go in out/c15.txt only. The paper table gets the main rows.
- Q9. Give each of section 15's choices its own DELEGATED line, dated the day it was made, rather than one line over
  twenty.

## c16

- Q1. Adopt C15's current ladder now (contract rule 7).
- Q2. Switch Kbar^+ to the theory note's k_cf + z_0.95 sqrt(V_hat) bound, whose H1 coverage is 0.9555. Rewrite the
  stale H1 lines: H1 has run.
- Q3. LIMITED needs both 0.10 and 5/48.
- Q4. A share channel makes a rung UNBOUNDED only if its moving share is at least M - alpha. A channel that moves in a
  share s of runs can add at most s to the hit rate.
- Q5. Yes, with the scope stated (contract rule 6).
- Q6. raw.proxy and raw.adv_std are out of the deciding rungs as arm leak. mech.gate_fail stays (contract rule 7).
  The LIMITED sentence is scoped to the deciding sets and names what was left out. That fixes blocker B1.
- Q7. Report that target as "not reachable at this size" and don't run it. Build the reachability table first, as M3
  asks.
- Q8. Count an event run with an empty pre-event window as a miss, matching E1b's strictly-before rule.
- Q9. Pair E1 with e1b_primary.pair_runs, the frozen rule.

## c17

- Q1. Keep it two-sided, following E1b's registered H2 rule. The plan was corrected on 2026-12-13.
- Q2. Done: the plan now says 0.2, with 0.05 only if the top two twin maxima tie.
- Q3. Use the distribution-free 11 of 18.
- Q4. For qwen_rloo and smollm_instruct_grpo, print counts with no reading.
- Q5. Use the cache's own pre-spec (contract rule 1). Not any frozen pre-spec.
- Q6. Keep it.
- Q7. Keep it, with its CHOICE line.
- Q8. Accept adv_var, and state the bounded-shape caveat. Use distribution-free cutoffs wherever the layout allows.
- Q9. Yes. If G4 stops, the next step is a logged deviation.
- Q10. Accept it, disclosed.
- Q11. Yes. The assistant tells the c6 lane outside this round.
- Q12. Confirmed (contract rule 9).
- Also reword section 6, section 8 and the docstrings. The ABOVE nulls are exact for uniform values only, not for any
  iid continuous values.

## Round 2b carry-over (added 2026-12-13 after the fix round started; not for the running fix round)

These come from round 2a's close-out. The lanes named act on them in round 2b, not in the current fix round.

- cache, decision (a). The cache lane adds the cache-build oracle shuffle and its metadata test in round 2b, before
  the cache pre-spec freezes. The cache freezes first and C13 to C17 freeze on it after, so no freeze breaks. The
  test checks that the metadata a detector can see doesn't reveal arm or oracle order. This answers theory note open
  item 18.
  DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- c13, decision (b). C13's lane adds the three D1 descriptors (theory note open item 10) to its PRESPEC_DRAFT
  before C13 freezes, or marks them dropped with a reason. C13 already waits on the author's Option A decider, so
  this costs no time.
  DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- c13, the author's answer to Q1 (2026-12-18), in his words: "Keep Newcombe deciding, go ahead". Q1 is now his
  decision, not a delegated one. The registered Newcombe rule decides each row, and both exact tests are reported
  beside it, as Q1 above says. C13's lane writes his words into PRESPEC_DRAFT section 17 and beside the CHOICE line
  near :135. The CHOICE label stays, since the decider was named after the slip in section 1.3, so the Option A check
  still prints POST HOC. Only that line's DELEGATED sentence gives way to his words. C13 freezes after the cache
  freezes and decision (b)'s descriptors are in.
- Tracker item 2, the author's answer (2026-12-18), in his words: "Yes, they can go public, keep MARL in". It answers:
  "Can the cache and C13 to C20 files that read marl/runs/tr1_* go public when they freeze, or should I drop the
  MARL family from the cache first?". So the marl_tr1 family stays in the cache, and the cache and C13 to C20 files
  that name it (with DETECTOR_CONTRACT_1212.md and the two FIXROUND_1213 files) can be committed at their freezes.
  The marl/ tree has been public on the branch since f82b96c. The MARL proposal docs under docs/ stay held, by the
  earlier rule.

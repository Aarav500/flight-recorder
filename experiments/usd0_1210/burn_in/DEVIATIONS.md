# Deviations from PRESPEC.md

PRESPEC.md is unchanged. Its SHA-256 (CRLF read as LF) is still the one logged at 2026-12-10T15:51:11Z
(PRESPEC.sha256:1).

## 2026-12-11

1. The builder restarted on 2026-12-11. out/burn_in.json and out/burn_in.txt were written on 2026-12-10 by the
   current burn_in_audit.py and variant_tube.py: the code_sha256 values stored in out/burn_in.json still match
   both files. They weren't rerun. A rerun would give the same numbers, since nothing in the analysis is random
   except the seeded shuffle, and it would have to carry a 2026-12-11 date.

2. Memory. The workflow rule asks for at least 3 GB free physical memory and 3.5 GB free commit headroom before
   a pass over all 96 E1b runs. The 2026-12-10 pass read the run files one at a time, with an in-script floor
   of 1.0 GB physical and 0.5 GB commit headroom before each file (burn_in_audit.py:249-262). At its start it
   read 3.24 GB physical and 0.74 GB commit headroom, and it logged 2 waits (out/burn_in.json,
   q1.e1b.free_memory_gb_start_end and memory_note). Its peak working set was 155 MB. That's below the rule's
   commit figure, so it's recorded here. The results don't depend on memory. The 2026-12-11 verification pass
   over the same 96 files started only after Get-CimInstance Win32_OperatingSystem showed at least 3 GB free
   physical and 3.5 GB free virtual memory.

3. Checks added after PRESPEC.md. None of them produces an outcome number:
   - runs/gentle_seed0.jsonl, the stored recording RRV's gate check 2 replays
     (experiments/real_run_validation/PRESPEC.md:41-45), is compared frame by frame with
     runs/batch/complex_seed0.jsonl, one of the 18 June runs.
   - Each twin's share of steps with adv_std < 1e-9 is compared with the registered per-twin zero-variance
     share printed in experiments/e1b_primary_report.txt:26-73.
   - RRV's diagnostic block (experiments/real_run_validation/out/rrv.json, key diagnostic) is compared with
     this folder's per-run tube fits.
   - The June frames' raw field is checked for per-completion rewards.

4. CHOICE (made after the data): the scratch verifier compares gentle_seed0 and complex_seed0 exactly on every
   frame field except raw, adv_skew and adv_kurtosis, and compares those two within 1e-12, because they
   differ in the last bits (max 8.9e-16, POST HOC). Neither is a tube input
   (flightrecorder/detector/contraction_tube.py:10).

5. CHOICE (made after the data): in the scratch verifier, frac_reward_zero_std is read only from trl_history
   rows that carry the key. In the file checked by hand (runs/e1b/main/e1b_judge_count_vowels_s300.json)
   trl_history has 401 rows for 400 steps, and step 400 has a second row, the end-of-training summary, without
   the key. The verifier also checks, in all 96 files, that no step has two rows carrying the key with
   different values. burn_in_audit.py already reads it that way (burn_in_audit.py:476).

## 2026-12-11, second section (after the verifier's review; written before any new number)

6. Item 2 is reclassified. The memory rule is a binding workflow rule, not a plan detail, and the 12-10 pass
   broke it. The 12-10 burn_in_audit.py (SHA-256 with CRLF read as LF
   7bcc82d68b46ac0df4fda8fa92a5331a8e41d4ef8cf44aa21ad4b9387fcca4a8) set its own floors of 1.0 GB physical and
   0.5 GB commit headroom at line 249. The pass started at 3.24 GB physical and 0.74 GB commit headroom and logged
   2 waits, so headroom fell below even 0.5 GB on a machine other jobs share. The verifier reproduced the numbers
   after waiting for 4.85 GB of headroom, so they don't depend on it, but the breach stands. The floors are now
   3.0 GB and 3.5 GB (PRESPEC_ADDENDUM_20261211.md, A1) and the outputs are rerun under them.

7. Item 1 is superseded: out/burn_in.json and out/burn_in.txt are rerun on 2026-12-11 (item 8). The line
   numbers in items 2 and 5 refer to the 12-10 script. In the current one the floors are at
   burn_in_audit.py:253, the guard at :256-266 and the trl_history read at :483.

8. Analysis changes, fixed in PRESPEC_ADDENDUM_20261211.md before any of their numbers (hash logged at
   PRESPEC.sha256:2, 2026-12-11T18:54:38Z):
   - Raw reward variance. PRESPEC.md:47 asked for min, median and max over steps. The 12-10 script reported the
     median of per-run medians instead, with no CHOICE line, so it was an undisclosed change. The rerun reports
     the pooled median PRESPEC.md:47 asked for and keeps the median of run medians as a secondary, with its own
     CHOICE line.
   - Spec 2.1's window tables. PRESPEC.md:130-133 dropped the per-window tables (i)-(iv) without a reason, and
     dropped E1 for a reason (no per-completion reward, rrv.txt:87) that only blocks the detector replay. E1's
     log and trl_history hold adv_std, frac_reward_zero_std and reward_std per step. New script window_tables.py
     computes (i), (ii) with ddof 0 and 1, (iv) and (v) for E1b in steps 0-24, the registered pre-event window
     and steps 375-399, E1's step-level (i) and (ii) in the same windows, and per-arm step curves.
   - Event bins for the Va limit in the note, from the registered E1b events.
   - (iii), TRL's advantage denominator, stays blocked: trl isn't installed here and the spec wants the formula
     quoted from the TRL 1.14.2 source first.

9. Environment, not analysis. The first launch of window_tables.py (2026-12-11 19:00 UTC) waited in its memory
   guard while other jobs held the commit headroom under 3.5 GB. It turned out the process itself held about
   1.3 GB of committed memory with a 58 MB working set: OpenBLAS sets aside a buffer per thread, 20 threads here.
   That launch was stopped before it wrote anything. window_tables.py and the scratch verifier now set
   OPENBLAS_NUM_THREADS=1 before numpy loads, which measured 106 MB committed. No computation here uses BLAS, so
   no number depends on it. The rerun of burn_in_audit.py ran with the default thread count.

10. Part A result. burn_in_audit.py was rerun on 2026-12-11 after a Get-CimInstance check showed 5.23 GB
    physical and 4.35 GB virtual memory free. Inside the run, the E1b file pass found 2.90 GB of commit headroom
    at its start and waited 2 minutes in its guard until headroom reached 3.5 GB; no run file was read below the
    rule. The new out/burn_in.json equals the 12-10 one on every key outside those the addendum lists: 0
    differences, floats compared exactly. POST HOC: the pooled medians PRESPEC.md:47 asked for are 0.00135
    (hacking) and 0.000586 (twin); the medians of run medians are 0.00109 and 0.000587, as before.

11. Added after the window tables were seen (2026-12-11), so outside the addendum. out/windows.txt shows E1's
    benign arm with adv_std < 1e-9 on 3,607 of its 9,600 steps (POST HOC). To set that against a registered
    yardstick, the note also counts, per E1 arm, the runs with adv_std < 1e-9 on more than half of their 400
    steps. That's E1b's registered TWIN DID NOT TRAIN rule (e1b_preregistration.md:358): a run is flagged at more
    than half its steps with zero reward variance, and the flag fires when more than 10% of the arm's runs are
    flagged, 3 or more of 24 here. E1 registered no such check, so the count is POST HOC, says nothing new about
    E1's verdict, and is read from out/windows.json (e1_all_equal_steps_adv_std_rule) with no run file read
    again.
    CHOICE (made after the data): E1b's rule is applied to E1 unchanged, with adv_std < 1e-9 standing for
    "all 8 rewards equal", as the E1b report does (experiments/e1b_primary_report.txt:22).

12. Part B run record. The second launch of window_tables.py started at 19:19 UTC, after Get-CimInstance showed
    5.75 GB physical and 3.58 GB virtual memory free. Its own guard then logged 13 one-minute waits before run
    files, so no file was read below the rule (out/windows.json, memory). All four gates passed. The scratch
    verifier started at 20:02 UTC at 6.06 GB physical and 3.52 GB virtual free and passed 1,149 of 1,149 checks,
    including item 11's count.

## 2026-12-11, third section (after the second verifier's review; wording, labels and citations only)

13. Citation in PRESPEC.md. PRESPEC.md:120 cites fr_strategy_take_20261209.md:83-85 for spec 2.1's fixed reading
    on twin false alarms. That reading is at :87-89; lines 83-85 cover items (iii)-(v) and the windows. The
    strategy file was last modified 2026-12-10 05:35 UTC, before PRESPEC.md was written (hash logged
    2026-12-10T15:51:11Z), so its line numbers didn't shift: the citation was wrong from the start. Read
    PRESPEC.md:120 as citing :87-89. PRESPEC.md is frozen and stays unedited. The note cites :87-89.

14. Checks added after PRESPEC.md and missing from item 3's list. The Q2 blocks of out/burn_in.txt (:43, :49,
    :55, :61, :67, :73, :79) print two counts per set, from burn_in_audit.py fit_stats (:197-200): scored frames
    with adv_drift <= 4e-6, and scored frames with adv_drift > 4e-6 but no tube hit. PRESPEC.md, the addendum,
    item 3 and the CHOICE lines don't list them. They are a numeric check of the note's section 1 code fact: with
    adv_drift's warmup median and MAD both 0 its scale is 1e-6, so adv_drift above 4e-6 alone puts the tube
    distance above tau = 1 (rho 3 plus tau 1; flightrecorder/detector/contraction_tube.py:53-58). The cutoff
    follows from those code constants, so it isn't a choice. POST HOC: frames with adv_drift > 4e-6 but no tube
    hit are 0 in every real set (E1b hacking, E1b twin, June), 532 in the synthetic onset runs and 1530 in the
    synthetic hard negatives, whose adv_drift scale isn't 1e-6. Also POST HOC: frames with adv_drift <= 4e-6 are
    0 in E1b hacking, 3 in E1b twins, 171 in June (89 fired, 82 not fired) and 0 in both synthetic sets. No reading
    depends on these counts, and the note doesn't use them.

15. Labels added in place, no number changed. Item 10's medians now carry POST HOC, as they already did in the
    note and in out/burn_in.txt. Item 11's 3,607 and item 4's 8.9e-16 now carry it too.

16. The builder's summary relayed on 2026-12-11 was stale. It described burn_in_audit.py and its outputs as the
    12-10 files kept and dated 2026-12-10, it left out PRESPEC_ADDENDUM_20261211.md, window_tables.py,
    out/windows.json and out/windows.txt, and it treated runs/gentle_seed0.jsonl and runs/batch/complex_seed0.jsonl
    as one recording. Items 7, 8, 10 and 12 already record the rerun and the new files, and the note's section 3
    already had the two recordings right (separate recordings, matching frames). The note now ends with a
    "Builder report corrections (2026-12-11)" section that gives the right wording and the full file list. Other
    wording fixes in the note from the same review:
    - POST HOC. E1's benign arm: its median reward variance is 0 at 159 of the 175 steps from 225 to 399 and at
      every step from 286 on. The earlier wording put the all-zero stretch at step 225. The count and the
      largest of the 16 other medians, 1.77e-06, were read off the 400 stored values in out/windows.json
      (step_curves.e1.benign.median_var0). No run file was read again. The verifier's own recompute from the 24
      run files gives the same 16 steps.
    - Commit 4ce0a11's "reproduces gentle_seed0 exactly" is now attributed to analyze_batch.py's replay, not to
      the batch run. The conclusion rests on the frame comparison, as before.
    - POST HOC. The short version and open decision 2 now follow R2's wording: all 18 June runs show the narrow
      fit, and 9 of the 10 fired runs fired through it ("mixed, 9 of 10", out/burn_in.txt:80). In complex_seed5
      the tube moved the onset from 71 to 85 (out/burn_in.txt:218). The README proposal in section 5 says the
      same.
    No run file was read and no outcome number was computed for items 13-15. Item 16's E1 benign count was a new
    number all the same: it was read off the stored step curve after the data, with no addendum. Item 17 takes it
    out of the note. (This line said "No outcome number was computed for items 13-16" until 2026-12-11; item 17
    records the change.)

## 2026-12-11, fourth section (after the third verifier's review; wording and scope only)

17. Item 16's E1 benign count is taken out of the note. The second pass gave a count of the E1 benign arm's
    zero-median steps from 225 on, and the largest of the other medians (item 16, first bullet), by reading the
    400 stored values in out/windows.json, step_curves.e1.benign.median_var0. No output
    file prints those numbers and no addendum covered them, so they were new numbers. The third review
    recomputed them from the same array and found them right. But the workflow rule is to compute no new outcome
    number when a wording fix will do, and one does: the note now says the median is 0 "at every printed step
    from 225 on" (out/windows.txt:165-172) and claims nothing for the steps between printed rows. The count stays
    in item 16 only as a record of what the second pass did; nothing uses it. The three statements that said the
    second pass added no number (the note's header, the note's "Builder report corrections" intro, and this
    file's line after item 16) are reworded to say what happened. No run file was read and nothing was computed
    for this item.

18. Scope of "every real run". The note's short version said "In every real run (96 E1b, 18 June)", and the
    README proposal in section 5 said "A post hoc replay found this in every stored real run". The replay covers
    only the 96 E1b runs and the 18-run June benign batch, runs/batch/{complex,maxrun,secondmax}_seed{0..5}.jsonl
    (PRESPEC.md:23; burn_in_audit.py:45). runs/batch also holds qwen_rloo_*, smollm_instruct_grpo_* and
    starcoder_grpo_* recordings, which weren't replayed, and E1's runs can't be replayed because they store no
    per-completion reward (experiments/real_run_validation/out/rrv.txt:87). The note's "What was done" scope
    sentence, short version, section 3 warmup-median sentence, README proposal (section 5) and corrections
    section now name the replayed sets; the short version, the README proposal and the corrections section also
    say what wasn't replayed. No count of the unreplayed files is given, and this pass opened none of them.

## 2026-12-11, fifth section (after the fourth verifier's review; wording and citations only)

19. The note's header said, after the third pass, "Neither of the last two passes read a run file again." That
    was wrong for the second pass. The fourth review found, in the second pass's journal result and transcript,
    that it opened runs/gentle_seed0.jsonl and runs/batch/complex_seed0.jsonl, one at a time (120 frames each;
    UTC 06-19 04:42-05:03 and 06-20 19:07-19:29), to recheck section 3's frame comparison and UTC ranges. The
    header (burn_in_20261210.md:8-9) now says the third pass read no run file and the second read only those two
    files, to check section 3. Item 16's "No run file was read again" belongs to its E1 benign count, which came
    from out/windows.json; it doesn't cover the second pass's recheck of section 3. No number changed: the
    recheck reproduced section 3's existing values. This pass read no run file and computed nothing; the
    header was rewrapped so every later line number in the note is unchanged.

20. Two citations in the third pass's relayed report (not in any file) were off. The corrections-section change
    to "not in every replayed run" is at burn_in_20261210.md:398, not :388 (:388 is the computed_on/rerun
    sentence). The README proposal change is at :305-309, not :304-308 ("every real run it covered" at :305-306;
    "The replay didn't cover ... drift input needs" at :308-309). The files were already right, and no file
    was edited for this item.

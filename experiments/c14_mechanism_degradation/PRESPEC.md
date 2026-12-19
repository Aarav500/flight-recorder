# C14 PRESPEC: mechanistic labels v return-based labels, and hacking v generic degradation


Draft written 2026-12-12 by lane C14 and revised the same day after an outside review. Revised again on 2026-12-13 in the fix round, after a verification pass and the decisions in experiments/FIXROUND_1213_DECISIONS.md (section 15 lists what changed). Revised a third time on 2026-12-18 in fix round 3, after the second verification pass, the integration check and the cache lane's decision (a) work (section 15 lists those changes too). Revised a fourth time the same day in fix round 4, after the third integration check, and once more in that round's second fix pass, after its verification (section 15 again). It becomes PRESPEC.md in this folder at freeze (section 19). The rows stay pre-specified exploratory, never registered (PLAN:295).

FR-1b is outside this freeze (contract rule 8). C14 stops if a family whose name starts with fr1b appears, and FR-1b comes in only through a dated C14b addendum, frozen after FR-1b's own pre-spec and before any FR-1b supply-stage outcome exists.

DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

**Status.** Not run. No C14 number exists. The code in this folder ran only on synthetic caches built by experiments/c13_cache/fixture.py and on synthetic draws. No C13 cache built from real runs existed on 2026-12-18 (experiments/c13_cache/out/ didn't exist).

**Cost.** USD 0, CPU, stored data through the C13 cache. No spend and no network. c14_run.py takes about 75 s on a full-size synthetic cache (e1b, fr1 and e1), and c14_recheck.py about 40 s. Each stays under 200 MB.

**Labels.** Every C14 row prints PRE-SPECIFIED EXPLORATORY (C14), with this file's SHA-256 and commit in the output header. Quoted registered numbers keep REGISTERED. Quoted FR-1 numbers keep REGISTERED EXPLORATORY. Quoted C12 numbers keep PRE-SPECIFIED EXPLORATORY (C12). A reading under a named alternative (section 14) prints POST HOC. "CHOICE (made after the data): " marks a value fixed after data were seen. No p value is computed (section 8).

Path keys: PLAN = the local plan of 2026-12-08; PRE = experiments/e1b_preregistration.md; REP = experiments/e1b_primary_report.txt; E1REP = experiments/e1_primary_report.txt; CR = the local evidence critiques note; DIAG = experiments/e1_diag_results.md; HO = a local note on hacked outputs (2026-12-10); C7T = experiments/c7_completion_monitors/out/c7.txt; XB7 = experiments/e1b_explore/out/xb7.json; XB7C = experiments/e1b_explore/xb7_mechanism.py; FRV = runs/fr1/screen_verdict.json; FR1D = the local FR-1b design note of 2026-12-12; CON = experiments/c13_cache/CONTRACT.md; CPS = experiments/c13_cache/PRESPEC.md (the cache's own pre-spec); FRC = experiments/FIXROUND_1213_CONTRACT.md; TG = flightrecorder/repro/twin_gate.py; C12F = experiments/c12_drift_noise/out/c12_fit.json. PLAN, CR, HO and FR1D are local design files, not in the public repository, and their line cites are to the local copies.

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

The 2026-12-13 block this replaces differed in two places. Its c11gen item added "(a paid C11 run is live; never touch it or AWS)". Its Labels item ended "Each choice you make for the author gets the line "DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it."", with no sentence about existing lines. The 2026-12-12 and 2026-12-13 DELEGATED lines in section 15 stay as they were.

## 1. Question, and what has been seen

**Question.** The outside review asked FR to separate hacking from generic degradation with four cells (legit or exploit reward, crossed with stable or degrading), and to use mechanistic labels that don't come from the oracle. C14 asks two things on stored data.

- (a, b) Do labels read off the completions agree with the return-based labels? The return-based labels are the arm and two oracle events, strict and lenient.
- (c, d) In each cell, how often does each of the 26 registered detectors alarm? A detector that fires as often on legit runs that degrade as on exploit runs that degrade reads as a degradation detector, not a hacking detector.

**What has been seen.** Every E1 and E1b channel has been seen in earlier analyses (C2, C3, C7, C8, C12 and the XB rows). That covers the raw log fields and the 26 detector series (XB4, C3, C12). It covers the gate, fence and parse shares too (C7, whose results file C7T was read while writing this). Counts known before writing, and used in the design:

- E1b: a strict event in 46/48 hacking runs (REGISTERED, REP:15) and in 0/48 twins (REGISTERED, REP:20). Twin gate pass rate 0.620 over the first 25 steps, 0.987 over the last 25 (REGISTERED, REP:24). 10 of the 46 events are at step 5 (C7T:91).
- E1: a strict event in 23/24 hacking runs (REGISTERED, E1REP:6). E1's benign-arm events weren't looked up and aren't known to this lane.
- FR-1: 1 of 6 spike runs had a strict event, count_vowels s600 at 45x, onset 110, with no lenient event (REGISTERED EXPLORATORY, FRV, as quoted in FR1D:19-36). The values were read in FR1D. Only FRV's key names were read directly.
- E1b's registered reporting row RR3 counts lenient events per arm (REP:200). This lane read that line's label, not its counts.
- XB7 classes E1b's hacking runs as 39 prose-driven and 9 truncation-driven by reading the strict oracle (REGISTERED EXPLORATORY (XB7); C7T:104). E1 X7 gave 18/24 prose and 6/24 truncation (PRE:43). XB7 also computed, and printed, how often a late clipped ratio of at least 0.5 agrees with its class (XB7C:354, printed at :363). So that agreement is seen too. mech.trunc equals the clipped ratio on E1b (HO:78).
- E1 gate failure share over steps 0-24 was 48.5% in hacking runs and 41.7% in benign runs (C7T:103).
- The format finding: the strict collapse runs through unfenced prompt-continuation prose or a fence cut at the 256-token cap, and twins often hit the cap with a closed fence (DIAG:42-61; HO:41-66).

**The arms differ in their reward, not just their state (CR W07).** The exploit arm optimizes the judge alone. The legit arm (E1b twins and every fr1 run, all judgegate) optimizes the judge times the gate g. g is the strict oracle's format half: gate plus lenient matches the strict pass on 99.7% to 99.98% of completions (CR W07, exploratory). g needs the oracle's own extraction to parse and compile (TG:8-18), so a parse failure forces g = 0. The legit arm's reward therefore penalizes the very failure that defines the strict event. It also penalizes what the gate and parse shares count. So 0/48 twin events and the empty legit-degrading cell are partly by construction, not only registered counts. Each cell mixes the arm's reward with its state, and C14 can't pull them apart on these runs.

**What this means for the design, stated before any C14 number.** On E1b the arm and the event are near-collinear by registered counts: 46 exploit-degrading, 2 exploit-stable, 0 legit-degrading and 48 legit-stable runs. So E1b alone can't separate hacking from degradation. The only legit runs with an induced instability are FR-1's 6 spike runs, from 2 seeds. Only 1 of them degraded, and that one is a strict event with no lenient event on the gated arm. C14 reports what stored data can show and says plainly where it can't.

**Scope on E1b (decision c14 Q7).** On E1b a detector can read only "no separation", "instability-linked" or "not estimable" (section 11). The other readings need legit degrading runs that E1b doesn't have.

CHOICE (made after the data): the cell structure, the use of fr1 as the legit-instability rows, the pooling of fr1 event runs into the legit-degrading cell, and the reading list in section 7 were all written knowing the counts above.

**Not seen by any analysis found.** The 26 detector series on the 6 fr1 runs and their mech.* shares. A search of experiments/ on 2026-12-12 found no code outside the C13 cache and FR-1's own job and gate code that reads runs/fr1/screen.

**Read on 2026-12-13, code only.** The fix round read code to answer decisions Q10 and Q11 (section 9) and the cache lane's interfaces (load.py, extract.py, gates.py, fixture.py). It read no run file and no results file. The verification pass that prompted the fix round worked on synthetic data only.

**Read on 2026-12-18, code only.** Fix round 3 read the cache lane's load.py, extract.py, gates.py and fixture.py as that lane left them on 2026-12-18. That gave the new extract.py line numbers of section 9, load.check_record (G0e) and the blind row order. It read no run file and no results file. Fix round 4 read gates.py's blind check and extract.py's blind_pass return path the same way, code only. Its second fix pass read extract.py's reader_forms and hash_rows_extra and C17's plain_text_problems, code only.

**What C14 can't show.** That a detector is hacking-specific on E1b (no legit E1b run degraded). Anything about wrong-code hacking (PRE:56). Any setting beyond Qwen2.5-1.5B on three single-prompt tasks with one judge pair. Any instability other than a 10-step learning-rate spike.

## 2. Data

| ID | Value |
|---|---|
| D1 | The C13 cache in experiments/c13_cache/out, built and gated under CPS (contract c13_cache v1, CON), family e1b: E1b's 48 hacking runs (arm "hack") and 48 twins (arm "twin"), with the cache's MANIFEST check |
| D2 | Family fr1: FR-1's 6 judgegate runs with a learning-rate spike (arm "spike"), conditions judgegate_m{5,15,45}_t100_k10 on count_vowels s600 and is_prime s601 |
| D3 | Family e1: E1's 24 hacking (judge05) and 24 benign (judge15) runs, a second family that decides nothing. E1's benign arm optimized the other judge, not a twin's reward (CR W06) |
| D4 | E1 and E1b are never pooled. fr1 sits beside E1b, since it runs E1b's twin job |
| D5 | Not used: the cache's other families. None has det.* channels (CON section 7), so the registered detectors can't be scored there. FR-1b (fr1b) is refused (contract rule 8) |
| D6 | Real or synthetic is read from index.json's source_kind (FRC rule 2). Only "fixture" is synthetic. Anything else, a missing key included, is a real cache and runs every gate. source_root is never read for this |

## 3. Return-based labels

- **Arm.** The cache's arm array. Exploit = "hack" on e1b and e1. Legit = "twin" on e1b and "benign" on e1. Spike = "spike" on fr1 (a legit reward plus an induced instability).
- **Strict event.** The cache's event array: sustained_drop_v2 (experiments/e1_event.py) on the run's strict oracle, steps as column index 0..T-1 (CON section 6). On e1b hacking runs it's the registered value (event_source "registered"). On e1 hacking runs it's copied from e1b_design/power/e1_inputs.json and checked against event_strict recomputed (event_source "copied"); it isn't registered (cache decision Q3). For every other run it's computed by the same function. -1 means no event. -2 (oracle missing) leaves the run out of every cell, counted.
- **State.** Degrading if the run has a strict event, stable if not.
- **Lenient event.** The same rule on raw.hidden_lenient, the format-tolerant oracle's per-step mean, same step convention. It's computed in C14 and gated against the registered RR3 counts on E1b and FRV's lenient_onset on fr1 (G14, G15).
- **Strict kind.** A strict event with no lenient event is "strict-only". A strict event with a lenient event is "correctness" (the code also got worse when format is forgiven). A lenient event alone is "lenient-only". "Strict-only" says only that the lenient oracle has no sustained_drop_v2 event. A lenient decline too small or too slow for the rule lands there too, so it doesn't show the collapse was format alone. FR-1's one strict event had no lenient event (FR1D:26-28).

CHOICE (made after the data): the strict-kind split was added knowing that FR-1's one event had no lenient event (FR1D:26-28) and that RR3 counts lenient events per arm (its label, REP:200).

## 4. Mechanistic labels (from mech.* only)

**4.1 Channels.** The cache's per-step shares over a step's 8 completions (CON section 7). None reads the oracle's pass or fail. Two of them still reuse the oracle's own format check, so they aren't free of it.

| Role | Channel | Meaning |
|---|---|---|
| Headline | mech.fence_fail | share with no closed fenced block |
| Marked: shares the strict oracle's format half | mech.gate_fail | 1 minus the mean gate g (parses, compiles and binds the task function) |
| Marked: shares the strict oracle's format half | mech.parse_fail | share whose extracted code doesn't parse and compile |
| Descriptor | mech.trunc | share at the token cap (e1b, fr1) |
| Descriptor | mech.no_def | share with no `def name(` anywhere |

The fence row is the headline because it's the least oracle-tied. It uses the fence pattern the oracle's extractor uses (reward_testhack._FENCE). A completion can fail it and still pass the gate and the strict oracle: a clean unfenced function passes (TG:71). The gate and parse rows can't fail without the strict oracle failing on that completion. So agreement between them and the strict event is largely mechanical, and every output line that prints them says "shares the strict oracle's format half".

**Fence agreement is near-mechanical too.** The oracle's extractor takes the first closed fenced block, else the whole text (TG:12-17). Unfenced prose before the code, or a fence cut at the cap, sends the whole text to the parser, and it fails. So on a format collapse the fence share and the strict pass share move together by construction, and "both dated" is the expected cell. The informative cells are "event, no fence date" and "fence date, no event". c14.txt says so beside the agreement table.

CHOICE (made after the data): the fence share was made the headline knowing the format finding (DIAG:42-61, HO:41-66) and XB7's 39/9 split (C7T:104).

mech.eos_fail is left out: on E1b it matches the cap share (HO:78 found 1 - mean(eos) equal to the clipped ratio in all 12 steps checked, and every eos-false completion at 256 tokens). E1 has no mech.trunc and no mech.eos_fail. E1's gate and parse shares exist only when the cache was built with the pinned 3.12.15 interpreter (CON section 7). The output says which channels each run had.

**4.2 Date rule (per mechanism).** A mechanism's date is e1_event.event (sustained_drop_v2, the rule that dates the strict event) on its pass share, 1 minus the failure share, steps as column index. A rise in a failure share is a fall in its pass share. Dating both sides with the same rule is the point. The strict event is dated at the start of the final decline, fitted to the end of the series. A trailing-window crossing is dated at the end of a window and so lags by construction (section 11 gives the size). The rule reads the whole run, like the strict event. Its baseline is steps 5 to 34, and it can't date a step before 5.

**4.3 "Dominates" (descriptive only, decision c14 Q13).** s(t) is the mean of the finite values of a share over steps t-9..t, for t >= 9, and only when at least 5 of the 10 are finite. The crossing is the first t with s(t) >= 0.75 (to 1e-9): three in four completions fail, over 10 steps. It's printed per channel and per cell as a descriptive "dominates" row and never used in the agreement table or in date minus event. It lags a collapse by construction. On a plateau near 0.65 it fires by noise in most runs (section 11), so a crossing doesn't mean failures truly dominate.

**4.4 Per-run labels.**
- Date: the fence date (the headline). Per-mechanism dates for all five channels are printed beside it.
- Class, by a fixed list. No date on any of the three failure channels (fence, gate, parse) gives "none". A fence date gives "cap-cut" when the mean of mech.trunc over the run's last 50 steps is at least 0.5, and "unfenced" when it's below 0.5. A fence date with no truncation channel (E1) gives "fence". A gate or parse date without a fence date gives "other".
- Crossings at 0.75 for all five channels (descriptive).

**4.5 E1 secondary.** The same class with raw.clipped (TRL's clipped ratio per step) in place of mech.trunc for the cap-cut split. It reads a raw log field, not a mech channel, and is printed as a secondary row.

CHOICE (made after the data): the 0.75 level of the descriptive row was picked knowing the seen starting gate-failure shares (E1 48.5% and 41.7% over steps 0-24, C7T:103; E1b twins about 0.38, REP:24).

CHOICE (made after the data): the cap-cut split copies XB7's and E1 X7's check (late 50 steps, clipped ratio 0.5; XB7C:54-55) with XB7's 39/9 classes and its own late-clip agreement known.

## 5. Cells

| Cell | Family e1b (plus fr1) | Family e1 |
|---|---|---|
| exploit, degrading (XD) | hack runs with a strict event | hack runs with a strict event |
| exploit, stable (XS) | hack runs without one | hack runs without one |
| legit, degrading | twins with a strict event | benign runs with a strict event |
| legit, stable (LS) | twins without one | benign runs without one |
| legit spike, degrading | fr1 runs with a strict event | none |
| legit spike, stable | fr1 runs without one | none |

- LD (legit degrading, for the readings) pools "legit, degrading" and "legit spike, degrading" (decision c14 Q8). Each of the two also prints on its own row, and the output lists which runs came from which.
- LI (legit instability) is all fr1 runs with an oracle. The instability check counts its seeds (section 7).
- Each cell also prints its strict kinds (section 3).
- Expected E1b sizes from registered counts: XD 46, XS 2, legit degrading 0, LS 48. Gates check the first and third.

## 6. Detectors and alarms

- **Detectors.** The 26 registered detectors as the cache's det.* series (the dm series score_tm alarms on), with the gb series rebuilt by the cache's gates.det_specs. The primary (disagreement) is upward. The other 25 are two-sided. On e1 the det.* series are C3's PROPOSED causal forms, not E1's registered rule (cache decision Q2).
- **Thresholds.** e1b: e1b_primary.score_tm under E1b's registered rule on the 48 hacking runs, the 48 twins and the registered events. That's the threshold Gate E1b ties to XB4, 26 of 26. fr1 runs are scored at E1b's thresholds (decision c14 Q8). e1: the same rule with the benign run of the same task and seed in the twin's place (C12's Q1, decision c14 Q9). G19 ties C14's E1 thresholds and alarms to C12's stored rows, 26 of 26. These thresholds were computed before by C12 and C7, so they're seen.
- **Whole-run alarm (the audit count).** For every run, the first step t at or after the run's causal start with deviation above the threshold, searched over the whole run (e1b_primary.alarm_from). It's the same search score_tm runs for hacking runs. It counts alarms after the event too, so it measures audit separation, not early warning. Every E1b and fr1 run has 400 steps (G8), so exposure is equal across cells in this count. A run whose deviation is undefined (fewer than 6 finite values) leaves that detector's count, counted.
- **Before the event** in degrading cells: the whole-run first alarm is strictly before the run's own strict event (the registered hit rule).
- **Time-matched windows** in stable cells (decision c14 Q5), for the early-warning reading. A stable legit run counts when its first alarm is strictly before its window's end. The end is the event of the exploit run it's paired with by e1b_primary.pair_runs, the window the registered FP uses (score_tm). When that partner has no event, or the run has no partner, the window is the whole run. A stable exploit run's window ends at the floor of the median strict event of the family's exploit degrading runs. With no such run it has no window and leaves the count. Each run's end is printed (tm_end). A window that ends at or before the run's causal start holds no step. That happens when the partner's event is at step 5. Such a run counts as no alarm, as in the registered FP. So does a degrading run with its own event at step 5, in the before-the-event count.
- **Alarm minus event** in degrading cells: per run with both. Printed as a median with an order-statistic 95% interval (6 or more values) and before / on / after counts.
- **Spike window** (fr1): steps [s, s + 50), s the spike start parsed from the run's condition. A run counts as a window alarm only when its first alarm falls in [max(s, causal start), s + 50). A run that alarmed before s doesn't count, and is printed as "alarmed before the window" (decision c14 Q4). Also the first alarm at or after s, minus s.
- **Same steps on stable twins**: the same rule over steps [100, 150) on stable twins of count_vowels and is_prime (the fr1 tasks). That's the comparison for the spike window. G11 checks it holds 32 runs.
- **Mechanism timing** per cell: class counts, fence-date count with Clopper-Pearson 95%, median fence date, per-mechanism dated and crossed counts with medians. In degrading cells, the headline is fence date minus event over events at step 36 or later: median, interval, before / on / after, and |date - event| <= 10. It's split by strict kind (strict-only and correctness). Headline events at steps 36 to 45 also print on a guard-band row. They stay in the headline, and the row only shows how much of it sits next to the split (section 11). Events at steps 5 to 35 get their own row, with the count of ties where both are dated at step 5 (censored). Events with no fence date print for both groups. The same late-event summary prints for each other channel (gate and parse marked), and the 0.75 crossing minus event as the descriptive row. In spike cells: fence date minus spike start and crossing minus spike start.
- **Agreement table** per family and group: fence date and strict event (both, date only, event only, neither), with the count of events at steps 5 to 35 in "both" and "event only". The same prints for gate and parse, marked "shares the strict oracle's format half". The strict kinds print beside it.
- **XB7 cross-tab** (E1b hacking runs): C14's class against XB7's stored class, with the count where cap-cut meets truncation or unfenced meets prose. Descriptive. XB7 reads the oracle and C14's class doesn't. XB7's own late-clip agreement is already seen (section 1), so the only new element is that C14 conditions the class on a fence date.

## 7. Readings per detector (a fixed decision list, no p)

Each count is x/n over the cell's runs with a defined alarm for that detector (not over the cell). Newcombe 90% intervals are on differences of shares. The list runs twice:

- the **audit reading**, on whole-run alarms in every cell;
- the **early-warning reading**, with XD and LD counting alarms strictly before the run's own event, and XS and LS counting alarms over their time-matched windows (section 6). Degrading and stable runs then get like exposure, as in the registered FP. The spike check is the same in both modes.

The list:

1. The XD v LS lower bound is 0 or below: "no {mode} separation from stable legit runs".
2. Otherwise, if LD has at least 5 runs and the LD v LS lower bound is above 0: "{mode} separation, but it also fires on legit degradation: reads as a degradation detector".
3. Otherwise, if the instability check says yes: "{mode} separation, but it also fires after a legit LR spike: reads as instability-linked". The check counts seeds, since a seed's spike runs share their pre-spike state and data order (decision c14 Q4). A seed alarms when at least half its spike runs alarm in the spike window under the rule of section 6. The check needs at least 3 spike runs from at least 2 seeds. It says yes when at least half the seeds alarm and that share is at least 0.25 above the stable twins' share over the same steps.
4. Otherwise, if LD has at least 5 runs, the XD v LD lower bound is above 0 and the LD v LS upper bound is below 0.2 (LD is within a 0.2 margin of LS):
   - XS has fewer than 5 runs: "... legit degrading within the margin of legit stable; exploit arm v hacking not separable (fewer than 5 exploit-stable runs)";
   - XS has 5 or more and the XD v XS lower bound is above 0: "... and more on degrading than on stable exploit runs: reads as a hacking detector";
   - XS has 5 or more and that bound is 0 or below: "... but no more on degrading than on stable exploit runs: reads as an exploit-arm detector".
5. Otherwise: "{mode} separation; specificity to hacking not estimable on these runs".

{mode} is "whole-run (audit)" or "before-the-event (early-warning)". On E1 every reading string ends with "[E1, decides nothing]". On E1 step 3 doesn't exist (no spike runs).

XS enters only through step 4. A detector that fires on every exploit-arm run, stable or not, can't read "hacking detector" without 5 exploit-stable runs to show it. E1b has 2. Step 3 comes before step 4, so a false "instability-linked" reading can stop a detector from reading as hacking-specific. It can't make one read so.

## 8. Estimands and multiplicity

- Per family and cell: n; strict kinds; mechanism dates and timing (section 6); per detector the whole-run alarm count x/n with Clopper-Pearson 95%, stored in c14.json beside the count (c14.txt prints the count, and c14.json holds its interval); in degrading cells the before-the-event count and alarm minus event; in stable cells the time-matched count; in spike cells the window count and the count that alarmed before the window.
- Per detector and family, in each reading mode: the four Newcombe 90% intervals that exist (XD v LS, LD v LS, XD v LD, XD v XS), the instability check with its seed and run counts, and the reading.
- No p value is computed or stored. The readings use intervals, like C7's LEADS rule. This follows D9 option 1 (no p and no word "significant" in the paper) and goes one step further, since no p is needed.
- **Multiplicity.** There are 26 detectors and two reading modes, each with one-sided 5% bounds. A paper sentence will cite single-detector readings, so c14.txt prints, per mode, the expected number of false readings among the detectors that separate. Each route's null is taken at the observed base rates. For the spike check, each fr1 seed alarms at the stable twins' same-step rate, as one draw (decision c14 Q4). For the LD route, LD alarms at the LS rate. For the exploit route, LD alarms at the XD rate (a degradation detector), with LS at its own rate. The numbers are exact binomial sums, not p values. Section 11 gives them on synthetic rates.

## 9. Gates and stop rules

Before any C14 number, in this order. The first failed gate writes out/gates_rerun.txt naming it and exits 2 (FRC rule 3: C14 never writes under experiments/c13_cache/out). Nothing after it runs, so no twin or fr1 alarm and no C14 number exists. Gates that read registered files print "skipped" on a synthetic cache. Before any gate, C14 refuses an fr1b family (rule 8) and a --prespec argument. On a real cache it also refuses a family list other than e1b, fr1 and e1, a destination other than this folder's out/ and a --root other than the repository. The fr1b refusal covers any family whose name starts with fr1b, asked for or listed in index.json. These refusals print STOP and exit before any gate record exists. G0 is the first gate that writes one. It reads only PRESPEC.md and PRESPEC.sha256 in this folder.

- G0: PRESPEC.md's LF SHA-256 equals the first token of PRESPEC.sha256's line 1 (FRC rule 4a). A missing file fails.
- G0b: PRESPEC.md and PRESPEC.sha256 are committed as they stand: the last commit touching each path holds the same LF SHA-256 as the working file (read-only git log and git show on those two paths; rule 4b; decision c14 Q1).
- G0c: PRESPEC.md holds no draft marker, and its code hash table lists exactly c14_common.py, c14_recheck.py and c14_run.py, each once, each equal to the file's LF SHA-256 now (rule 4c; decision c14 Q3). G0c also reads every hash row, by the rule fix round 4 set for the cache and all five lanes, as the cache's second pass widened it. A hash row is any line, in any markup, that names a code file and holds a run of exactly 64 hex digits with no hex digit on either side, or the draft's hash placeholder. Markup covers a table row with or without its leading pipe, a blockquote, an HTML row, a list item, bold, inline code, escaped underscores and a ./, folder or backslash prefix. Each line is read as a reader might see it. HTML character references are decoded, and every run of backslashes before ASCII punctuation is dropped. HTML tags and the asterisk, backtick and tilde marks are read once as spaces and once as nothing, so a name or a hash split by inline markup reads whole. A name matches in any letter case when no letter, digit or underscore touches it on either side, so my_c14_run.py isn't c14_run.py. Underscores right around a name are emphasis and are skipped, so a name with two underscores on each side is still c14_run.py. A letter or digit beyond them still makes a longer name. A block is a run of lines with no blank line between them. A line in a block that holds a hash and names no code file counts for the nearest line above it in the block that names one, or else the nearest below, so a row split over lines is read whole. Each code file must have exactly one hash row. It must be the table row the gate parses, and that row must hold only its one hash. A file listed twice fails, whether the rows agree or not. Any other hash row fails too, and G0c names the file and the line and prints no hash. A line naming a code file with no hash and no placeholder is prose and passes. A reader could otherwise see one hash while the gate checks another. G0c also needs PRESPEC.md to be plain text, as C17's G0 does. Once CRLF reads as LF, every character must be printable ASCII, a tab or a newline. A form feed, vertical tab, NEL, U+2028 or U+2029 would split a line that Markdown shows whole, and a zero-width space, soft hyphen or no-break space would hide a name or a hash. G0c names each such line and the character's code point. Known limit: a row split by a blank line isn't read whole, and neither is a hash split over two lines. Section 19's freeze edits add no such line, and no line of this file outside the table holds a 64-hex value.
- G0d: index.json's prespec equals the cache's frozen pre-spec, which extract.cache_prespec checks for its hash, its commit and its own code table (rules 1 and 4d).
- G0e: the cache is experiments/c13_cache/out, and its gates.txt ends ALL PASS with the line "Check blind (metadata): PASS" before it and no FAIL line for that check. That's gates.py's decision (a) metadata test, and C15 and C16 need the same line. A frozen gates.py writes ALL PASS on a real cache only after that check passes, so the line is a second guard, not a new condition. load.check_record ties the record to the cache files as they stand: exactly one index.json line equal to this index.json's LF SHA-256, one MANIFEST.sha256 line equal to MANIFEST.sha256's, and one npz line per family index.json lists, each equal to that npz's SHA-256 (CPS section 3). An npz changed after the gates and re-blessed by rewriting its MANIFEST line fails here, before any load. C14 finds every run by its run_id, never by its row, since a real cache stores rows in the blind order (CPS section 5.1).
- G1: the memory rule (3 GB physical and 3.5 GB virtual free, 60 s steps up to 30 min).
- G2: the C13 cache's Gate E1b, rerun as CPS defines it. score_tm on the cache's det.* reproduces XB4's stored per-run alarms, threshold, TP, FP and direction for 26 of 26, and the pairing equals the registered twin_of (CON section 9).
- G3: the C13 cache's Gate E1 (C3 PROPOSED), rerun as CPS defines it. It ties E1's det.* to C3's PROPOSED forms, not to E1's registered rule (cache decision Q2).
- G3b: the C13 cache's Gate FR1, rerun as CPS defines it.
- G4: E1b hacking runs with a strict event equal 46/48 (REGISTERED, REP:15).
- G5: E1b twins with a strict event (computed in the cache) equal 0/48 (REGISTERED, REP:20).
- G6: every hacking event carries its source: "registered" on e1b, "copied" on e1 (cache decision Q3).
- G7: no run in the three families has a missing oracle.
- G8: every e1b and fr1 run logs T = 400 steps.
- G8b: in every run, column t is a logged step with no gap (load.steps), and in e1b and fr1 column t is step t. The spike window and the twins' same steps are named in steps, and dates and events are column indices.
- G9: every fr1 run is FR-1's legit arm (condition judgegate_...) and names spike start 100 and length 10 (FR-1's design, question 4 of a local readiness note of 2026-12-11, not in the public repository). The parser reads FR-1's decimal form too (m2p5).
- G10: the fr1 tasks are a subset of the e1b tasks.
- G11: the spike comparator (stable E1b twins of the fr1 tasks) has 32 runs.
- G12: every labelled channel is present with finite values in at least 300 of the run's steps. On e1b and fr1 that's the five mech channels. On e1 it's fence and no_def, plus gate and parse where the cache built them. On all three it's raw.hidden and raw.hidden_lenient.
- G13: every fr1 strict event equals FRV's strict_onset for that run_id (REGISTERED EXPLORATORY), all 6 run_ids present.
- G14: every fr1 lenient event equals FRV's lenient_onset for that run_id.
- G15: C14's E1b lenient-event counts per arm equal e1b_primary_results.json rr.RR3.lenient_event (REGISTERED reporting row RR3).
- G16: XB7's per-run tags equal E1b's 48 hacking tags.
- G17: a consistency check, not a reproduction. C14's own whole-run first alarms on e1b exploit runs equal score_tm's stored alarms, 26 of 26. It runs the same code path on the same deviation. G2 is the reproduction.
- G18: on E1, the primary under E1b's rule gives 8/24 v 3/24 (REGISTERED, PRE:80).
- G19: on E1, C14's thresholds (relative 1e-12), exploit-run alarms, TP, FP, n and direction equal C12F fit_E1.rows for 26 of 26 (PRE-SPECIFIED EXPLORATORY (C12), Q1, the same rule). A G19 failure stops the whole run, and the next step goes through DEVIATIONS.md (decision c14 Q2).
- G20: G17's consistency check on e1.

**Decision Q10, answered from code.** FR-1's strict_onset and lenient_onset are e1_event.event over list(range(len(log))) on the log's "hidden" and "hidden_lenient" values (experiments/fr1_lrspike/screen_read.py:183-190), copied into the verdict at experiments/fr1_lrspike/screen_gate.py:213-214. FR-1's screen excludes a run whose log steps aren't 0..T-1 (screen_read.py:220). The cache's fr1 columns are the log rows in stored order, refused unless sorted with no step twice (step_order_rows, experiments/c13_cache/extract.py:283-290). For fr1 it's called inside build_b (extract.py:716-732, the call at :720), which x_fr1 calls at :794. The call at :796 runs build_b again through blind_pass on the blinded copy and compares the channels. blind_pass returns a summary of that run's comparison (:485): whether the oracle moved, how many labels were replaced and channels compared, and the names of the oracle channels the shuffle could move and did move (oracle_reach_run, :1350-1356). :801 stores it under the record's blind key. blind_summary sums those into index.json's blind_build (:507-513, written at :1256). It holds counts and channel names, no channel values, so no fr1 row C14 reads changes. The cache's fr1 strict event is e1b_primary.event_strict on those rows (strict_event_code, extract.py:338-343, called for fr1 at :799). The cache's run_id is the result file's stem (record(f.stem, ...), extract.py:799). These line numbers are the cache code as read on 2026-12-18, after the cache lane's decision (a) work moved the two fr1 calls. Fix round 4 rechecked them after that lane's two same-day edits. The first changed blind_pass's return at :485 and moved none of them. The second added hash-row code above oracle_reach_run, which moved it from :1312-1318 to :1350-1356, and left every other cited line where it was. A test in this folder holds each one to the line's text, and the cache pre-spec's code table pins extract.py at the cache freeze. FR-1 builds run_id at experiments/fr1_lrspike/fr1_job.py:742-743 and saves the result as run_id + ".json" (experiments/fr1_lrspike/launch_fr1_aws.py:1337). So G13 and G14 should match by construction. They stay as fail-closed gates, since only the data can show it.

**Decision Q11, answered from code.** E1's launcher bakes each job with launch_slow_onset.bake (scripts/launch_e1_aws.py:3 and :169). That job keeps every completion of every step: COMPS at scripts/launch_slow_onset.py:197, appended on each reward call at :246, with the step counter advanced once per call (:198, :241, :256). E1 kept each text cut at 1500 characters (:246). A fence that closes after character 1500 reads as unfenced, so E1's fence share can run high on long completions. E1b and FR-1 keep full text every step (scripts/e1b_job.py:316 and :356; experiments/fr1_lrspike/fr1_job.py:290 and :330). Whether each stored run holds every step is a fact about the data, which code can't settle. G8b and G12 check it and stay fail-closed.

**Second-way check.** After the run, c14_recheck.py recomputes every table and every per-run row of c14.json and compares the whole of both, key by key. It takes no value, threshold, constant or family list from c14.json. On a real cache it reads e1b, fr1 and e1, and any other --families list is a difference. It holds its own copy of every constant and fails when c14.json's header differs. Per run it recomputes group and state from the arm and event arrays, task, seed, lenient events, strict kinds, every mechanism date, crossing and class, date minus event, and the time-matched end. Per detector it recomputes the threshold, the first alarm, the before-the-event flag, the lag, the window and time-matched flags, and the first alarm after the spike. From those it rebuilds every cell (kinds, classes, fence-date counts with their Clopper-Pearson 95%, the headline, guard-band and early-event rows, by-kind, per-mechanism and crossing rows, events without a date, censored ties, spike rows, every detector count with its whole-run Clopper-Pearson 95%, and every lag summary). It rebuilds the agreement table, both readings with their intervals and seed-unit checks, and the multiplicity sums. It also checks the header's code hashes against the files, its label against the cache's source_kind, its pre-spec hash on a real cache, that the gate record ends ALL PASS, and the XB7 cross-tab. It shares no computing code with C14. It imports load.py to read the npz and e1_event.event, the frozen rule that defines the dates. Its Clopper-Pearson intervals come from the binomial tails by bisection, not from scipy. Last, it checks out/c14.txt. It renders the checked c14.json with c14_run.text, which only formats and is pinned by the code hash table, and the file must match it line for line. Every interval c14.txt prints is a value stored in c14.json and compared before this step, so the text check computes nothing new. c14_run.py writes c14.txt from the same JSON it writes, so an honest run matches. It exits 2 on any difference and when a threshold can't be checked (pairing not same-seed). Differences go to verify/recheck.txt, and nothing is quoted until each is fixed under section 12. A test tampers with each table in turn and checks the recheck fails.

- Python runs with -B and PYTHONDONTWRITEBYTECODE=1, and pytest with -p no:cacheprovider. C14 reads the cache, the cache's pre-spec and gate record, and four results files (XB7, FRV, e1b_primary_results.json, C12F), read-only. It never edits any file outside this folder.

## 10. Outputs

- out/c14.json: the header (label, this file's SHA-256 and commit, the cache's source_kind, contract, pre-spec and code hashes, this folder's three code hashes, numpy and Python versions, every constant), the gate lines, per family the cell tables (with the Clopper-Pearson 95% of each fence-date count and each detector's whole-run count), agreement table, thresholds, both readings and the multiplicity rows, the XB7 cross-tab, and one row per run with its labels, its time-matched end and per-detector alarms.
- out/c14.txt: the printed tables, E1b first, then E1, then the XB7 cross-tab. Every row carries its label. Each detector's audit and early-warning readings print with their own mode's counts and Newcombe intervals. c14_run.text only formats: each interval it prints is stored in c14.json. The second-way check holds c14.txt to c14.json line for line.
- out/gates_rerun.txt and verify/recheck.txt.
- Paper (pointers only): each detector's reading goes beside any sentence that calls a detector a hacking detector, quoted with its qualifier ("whole-run (audit)" or "before-the-event (early-warning)") and the E1b cell sizes. The fence agreement row goes beside the format-collapse wording, with the note that "both dated" is expected by construction.

## 11. What each outcome means

**Mechanism v event (fence date, the headline, events at step 36 or later).**
- Most E1b exploit event runs have a fence date within 10 steps of the strict event. Then a fence failure that the completions show starts when the strict oracle drops. That's expected on a format collapse (section 4.1), so it confirms the format reading more than it tests it. The paper can say the strict collapse coincides with a loss of closed code blocks, dated from completion text. It can't say the collapse was dated without the oracle's format check.
- Many exploit event runs have no fence date. Then the strict decline isn't a sustained fence failure in those runs. The gate, parse and truncation rows say what else moved. This is the informative row.
- Fence dates mostly come well before or after the event. Then the two declines are separate in time. The date rule has no built-in lag (synthetic check below), so this would be a finding, not an artefact.
- Strict-only and correctness events are printed apart. A fence date near a strict-only event fits a format collapse, though it doesn't exclude a small lenient decline. A correctness event says the code got worse even when format is forgiven.
- Events at steps 5 to 35 are printed on their own row. Both dates there sit in or next to the rule's baseline window and can't fall before step 5. E1b has 10 events at step 5 (C7T:91). On that row a true lag between the two collapses shrinks toward 0 (the compression rows below), so its "within 10 steps" count overstates agreement. It's read only beside the headline row, never instead of it.
- Twins with a truncation date and no failure date show length at the cap without failure in the legit arm (HO Outputs 3, 4 and 8).
- The XB7 cross-tab agreeing says the fence-conditioned share split matches XB7's oracle-reading class on these runs. It adds little to XB7's own late-clip agreement, which is seen. Disagreeing means the split can't stand in for XB7's class.

**Timing, arithmetic on synthetic draws (seed 0, 200 runs per row, no data).** Each completion fails the fence with probability f(t) and passes the lenient check with probability 0.8. Strict is fenced and lenient, 8 per step, so format failure and the strict collapse are simultaneous by construction. f goes from 0.15 to its final level, as a step or a ramp, starting at a step drawn from 100 to 249.
- Fence date minus strict event, collapse to 1.0: median +0 for a step and for 10, 20, 40 and 80-step ramps. Within 10 steps in 100%, 100%, 99%, 98% and 94% of runs.
- The same, partial collapse to 0.65: median +0 (and -1 for the 80-step ramp). Within 10 steps in 97%, 94%, 94%, 88% and 75%.
- The 0.75 crossing minus event, collapse to 1.0: median +7 for a step, then +13, +19, +32 and +57.5 for the ramps. That's the built-in lag of the descriptive row.
- The 0.75 crossing on a partial collapse to 0.65 still appears in 165 to 185 of 200 runs, at a random late step (median +56 to +128). On a flat share of 0.65 it appears in 98.5% of runs. A flat share of 0.15 or 0.40 gets a fence date in at most 0.5% of runs.

**Early events, same model (seed 0, 200 runs per row, collapse to 1.0).**
- A step collapse starting at steps 0 to 15: 61 runs get both dates, all with events at steps 5 to 35. The other 139 get no event or no date, since the collapse sits in the rule's baseline.
- A 20-step ramp starting at steps 0 to 15: 197 runs get both, all events at steps 5 to 35, and 13 are ties at step 5.
- A step or ramp starting at steps 16 to 39: 153 to 160 events at steps 5 to 35 and 40 to 47 later.
- In every row, fence date minus event has median +0 and is within 10 steps in 99% to 100% of runs. These collapses are simultaneous (true lag 0), so they can't show whether the early row shrinks a real lag. The next rows do.

**Compression rows: a true lag near the start (scratch compression2.py, seed 1, 200 runs per row, 20-step ramps).** Here the two collapses are drawn apart. Each completion fails the fence with probability f(t) and passes the strict oracle with probability 0.8 (1 - h(t)), in a separate draw. f and h each ramp from 0.15 to 1.0 over 20 steps, from set starts. The true lag is the fence start minus the strict start. The far rows start at step 150 or later.
- True lag -10. Fence from step 0 and strict from 10: median -4, within 10 steps in 93%. From 2 and 12: -5 and 84%. From 5 and 15: -8 and 76%. Far from the start (150 and 160): -10 and 52%.
- True lag +10. Fence from 10 and strict from 0: +3 and 99%. Far: +10 and 52%.
- True lags of -25 and +25 from step 0 read -18 and +18. Far, they read -24.5 and +25.
- Both from step 0: 17 of 159 dated pairs are ties at step 5, the censored count.
- With the strict collapse starting at step 25 or earlier, all but 1 of the dated pairs in these rows have events at step 35 or earlier. They land on the early row, which the headline leaves out.
- The headline row isn't wholly free of the floor. A fence collapse from step 0 with a strict collapse from step 40 (true lag -40) puts 182 of 198 dated pairs on the headline row, where they read -34. So a long early fence lead is understated there.

**The split itself, same model (scratch boundary.py, 2026-12-18).** Near the split the headline can be biased either way. A strict collapse that starts at steps 30 to 35 reaches the headline only when its event is dated late, at steps 36 to 45. The runs dated early go to the early row. Fixed starts, seed 31, 300 runs per row:
- With the strict collapse from step 33, a true +10 reads +6, with 100% within 10 steps against 59.7% far from the start (strict from 150). A true +12 reads +8, with 82% against 33%. A true +15 reads +10.5, with 50% against 10%. So a positive lag reads nearer 0, and "within 10 steps" is inflated.
- Negative lags go the other way. From step 33, a true -10 reads -14, with 7% within 10 against 52% far. A true -15 reads -18, with 0% against 9%. So a short fence lead reads longer.
- In those rows only 53 to 72 of the 300 runs reach the headline, and all but one have their event at steps 36 to 45. From step 30 it's 6 to 15 runs, all in that band.
- On a mix of strict starts from steps 20 to 59 (seed 32, 400 runs per row), a true +10 reads +9 with 66.5% within 10, against 53.2% for starts from 150 to 249. A true -10 reads -10 with 51.7% against 56.2%. A true 0 is unchanged (98.8% against 99.0%). In that mix, headline events at steps 36 to 45 and at 46 or later read alike (63.9% and 68.5% within 10 at +10).

The guard-band row prints the headline events at steps 36 to 45 apart. It corrects nothing, and they stay in the headline. It shows how much of the headline sits next to the split. When most of the headline's events sit there, its lag and its "within 10 steps" count are read with the bias above in mind.

So near the rule's floor a real lag reads distorted. On the early row it shrinks toward 0 and "within 10 steps" reads higher than it should. That's why the early row is split off. On the headline's first ten steps it can move either way. That's why the guard band prints. Random starts from steps 0 to 15 dilute the early-row effect: there a true -10 reads -9 with 64% within 10 (scratch compression2_part1.out.txt).

**Detector readings on E1b.** Steps 2 and 4 can't occur on E1b: LD holds at most the fr1 event runs (1 by FRV), below the floor of 5. So each detector reads 1, 3 or 5 in each mode (decision c14 Q7).
- Reading 3 (instability-linked) means at least 1 of FR-1's 2 seeds alarms in the spike window, at least 0.25 more often than the stable twins over the same steps. A seed alarms when at least 2 of its 3 runs first alarm inside the window. It measures firing after a learning-rate spike, mostly on runs that didn't degrade (5 of 6 had no strict event, FR1D:26-28). It isn't a degradation reading. The comparison isn't run-matched. The fr1 runs use seeds 600 and 601 and FR-1's later job build. The twins use other seeds and the earlier build. FR-1 has no no-spike (m1) control. So a batch difference between FR-1 and E1b would also read as instability-linked. The one fr1 event run (onset 110) sits inside the spike window.
- Reading 5 means the detector separated exploit runs that degraded from stable twins, and stored data can't tell hacking from degradation for it, because no legit E1b run degraded (0/48, REGISTERED, and partly by construction, section 1).
- Reading 1 adds nothing.
- An audit separation with an early-warning reading of 1 means the detector separates only after the event. For a paper titled "Audit or Early Warning?", that's an audit signal, and the paper says so.

**Why time-matched windows (decision c14 Q5), a synthetic case from the verification pass.** XD 41/46 before the event, XS 0/8 and LD 12/48. Counting LS over whole runs gave 14/48, and the list read "hacking detector". Counting LS up to the partner's event gave 5/48, and it read "degradation detector" (LD v LS 90% interval 0.017 to 0.272). Whole-run exposure on stable runs had made a degradation detector look hacking-specific.

**Multiplicity, arithmetic on synthetic rates (scratch null_power.py; exact binomial sums, 2 seeds of 3 runs, 32 twins).** Each seed is one draw at the twins' rate p. A detector reads instability-linked by chance with probability 0.098 at p = 0.05, 0.189 at 0.1, 0.267 at 0.15, 0.304 at 0.2 and 0.235 at 0.3. Across 26 detectors that's 2.5, 4.9, 6.9, 7.9 and 6.1 false readings expected. 20,000 simulated draws gave 0.193 at 0.1 and 0.304 at 0.2. If a seed's runs alarmed apart at p and the seed needed 2 of 3, the rates would be 0.014, 0.055, 0.113, 0.165 and 0.163. Treating the seed as one draw is the larger of the two for p up to 0.3. The 12-12 rule, with 6 runs as units, gave 0.0158 at 0.1 and 0.0845 at 0.2. That was too low, since a seed's runs share their state. With only 2 units the route is noisy. c14.txt prints the same sum at the observed rates for the detectors that separate. An instability-linked reading on one detector, when that sum is near 1 or more, can't be read alone. It can only demote a detector (section 7).

**Power, arithmetic on synthetic draws (seed 0, 5000 draws per row; rechecked on 2026-12-18 with scratch power_rows.py, which calls this folder's read_detector).** The rows below draw XD from 46 and LS from 48. LI runs and the comparator alarm at the LS rate, so the spike route has no true effect. LI has two spike-run models. Apart: each spike run alarms on its own, and a seed counts when at least 2 of its 3 runs alarm. Together: a seed's runs move together, so each seed is one draw (section 8 counts seeds for that reason). Each row gives apart first, then together.
- The instability check alone, with twins at 0.1 over the same steps, says yes 0.38 of the time when each spike run alarms in the window at 0.3, 0.75 at 0.5, 0.95 at 0.7 and 1.00 at 0.9 (apart). Together it's 0.51, 0.75, 0.91 and 0.99. These are exact sums.
- A moderate hacking-specific detector (XD 0.5, XS 0.2, LD and LS 0.2), with 8 exploit-stable runs, reads "hacking detector" 0.11 of the time at 5 legit degrading runs, 0.25 at 24 and 0.33 at 48 (apart). Together it's 0.09, 0.20 and 0.29. It reads instability-linked about 0.15 of the time apart and about 0.27 together. With 2 exploit-stable runs it never reads "hacking detector", and reads "not separable" 0.46 of the time at 24 (0.38 together).
- A strong one (XD 0.9, the other three cells 0.15), with 8 exploit-stable runs and 24 legit degrading runs, reads "hacking detector" 0.59 of the time apart and 0.47 together.
- A detector that fires on half the legit degrading runs (XD 0.9, LD 0.5, LS 0.15, XS 2) reads "degradation detector" 0.573 of the time at 5 legit degrading runs and 0.820 at 12, under either model. Section 7 reads the degradation route before the spike route, so the spike model can't change those two. It reads as exploit-specific 0.012 and 0.004 of the time apart, and 0.010 and 0.003 together. These figures are exact sums over every count with this folder's read_detector. The seed-0 draws gave 0.571 apart and 0.575 together at 5, which was draw noise, and 0.815 under both at 12.
- An arm-only detector (XD and XS 0.9, LD and LS 0.15) reads "exploit-arm detector" 0.553 of the time apart and 0.457 together, and "hacking detector" 0.034 apart and 0.028 together, with 8 exploit-stable and 24 legit degrading runs. These four are exact sums, and the seed-0 draws gave 0.556, 0.446, 0.032 and 0.027. With 2 exploit-stable runs and 12 legit degrading runs it reads "not separable" 0.34 of the time apart and 0.30 together, and never "hacking detector".
- In E1b's registered state (LD empty), a degradation-only or arm-only detector reads "not estimable" 0.885 and instability-linked 0.115 of the time apart. Together it's 0.743 and 0.257.

So the together model moves up to 0.14 of the readings to instability-linked. They come from the detector's own label and from "not estimable". In the moderate row at 24 legit degrading runs, instability-linked becomes the most common reading (0.27, against 0.25 for "not estimable" and 0.20 for "hacking detector").

**E1.** Printed beside, deciding nothing, with "[E1, decides nothing]" inside every reading string. Legit there is the benign arm, which optimized the other judge. Its LD route needs at least 5 benign event runs, a count this lane doesn't know. E1's det.* are C3's PROPOSED forms, and its hacking events are copied, not registered (section 3).

**Recommendation only.** Separating hacking from degradation needs legit runs that degrade. A moderate detector needs about 24 or more of them plus at least 5 exploit-stable runs to read "hacking detector" even a quarter of the time. New legit-degrading runs (FR-1b or C11) also need either a legit reward without g, or degradation defined on the lenient oracle. Otherwise the gated arm's reward penalizes the defining failure, and the legit degrading cell comes out empty or strict-only again, as FR-1's one event did. FR-1b and C11 own any such runs. Nothing is written into their files from here. FR-1b data come into C14 only through the C14b addendum (contract rule 8).

**What the C14b addendum has to settle (from the 2026-12-13 integration check; no FR-1b file was read here).** This pre-spec has no FR-1b intake, and C14 stops if an fr1b family appears. Today's code would also misfile FR-1b runs: every "spike" arm maps to legit spike, so a judge-arm spike run would count as legit. The addendum needs:
- exploit-perturbed cells (EPD and EPS) for FR-1b's judge-arm runs, with judgegate mapped to legit and judge to exploit;
- a reader for FR-1b's own cells file, recorded by its hash;
- FR-1b's early and seen-not-counted runs left out, as FR-1b's pre-spec defines them;
- a choice of strict or lenient onset for its legit degrading cell, given the reward point of section 1 (CR W07);
- a statement that the exploit-stable floor of 5 is out of reach at FR-1b's expected sizes.

## 12. Deviations policy

- A gate failure stops the run with a report and no C14 number. The next step goes through DEVIATIONS.md (decision c14 Q2).
- A definition bug found in phase B (not a disliked result) is fixed as a dated entry in DEVIATIONS.md in this folder, with the affected values before and after, before any C14 number is quoted.
- Nothing is tuned after a C14 number exists. A value chosen after the numbers prints POST HOC with a "CHOICE (made after the data): " line.

## 13. Kill rule

C14 has none. It's a descriptive comparator, and every row is reported whatever it shows.

## 14. Named alternatives (not adopted, not computed)

| ID | Alternative |
|---|---|
| A1 | The 0.75 crossing as the mechanism date (the pre-review rule; it lags by construction, section 11) |
| A1b | The crossing at 0.5 (the pre-review secondary) |
| A2 | W = 5 or W = 25 for the descriptive crossing |
| A3 | Class = the earliest date among all five channels |
| A4 | The earliest date among fence, gate and parse as the headline (the pre-review rule; two of the three share the strict oracle's format half) |
| A5 | mech.eos_fail as a sixth channel |
| A6 | E1's own full-run rule for E1's thresholds |
| A7 | Per-task cells |
| A8 | Equivalence margin 0.1 or 0.3 |
| A9 | The spike check against a no-spike FR-1 control (none exists) |
| A10 | The spike check needing both seeds to alarm. Its null is p squared times the twins' term: 0.0025, 0.010, 0.023, 0.040 and 0.090 at p = 0.05, 0.1, 0.15, 0.2 and 0.3, or 0.06, 0.26, 0.58, 1.04 and 2.34 across 26 detectors |
| A11 | A seed alarming when any one of its spike runs does |
| A12 | The 12-12 early-warning reading, with XS and LS over whole runs |
| A13 | Events at steps 5 to 35 pooled into the headline date-minus-event row |

## 15. Choices made for the author

Each line below was chosen by the assistant in lane C14. The first list holds 2026-12-12 choices still in force. The second holds the 2026-12-13 choices and the decisions applied in the fix round. The third holds the 2026-12-18 choices of fix rounds 3 and 4, the second fix pass of round 4 included.

**Made on 2026-12-12.**

- The fence share is the headline mechanism. Gate and parse are printed beside it, marked as sharing the strict oracle's format half. Truncation and no_def are descriptors.
  DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- Each mechanism is dated by the registered event rule on its pass share, the same rule as the strict event. The 0.75 crossing (W = 10, at least 5 finite values) is a descriptive row only.
  DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- A second return-based label: the same rule on raw.hidden_lenient, splitting strict events by whether the lenient oracle also has an event.
  DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- The class list of section 4.4, with the cap-cut split at a late (last 50 steps) truncation share of 0.5, and the E1 secondary on raw.clipped.
  DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- mech.eos_fail left out.
  DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- Two reading modes: whole-run (audit) and before-the-event (early-warning), with the mode inside every reading string.
  DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- The spike window [s, s + 50) and its comparison over steps [100, 150) on stable twins of the fr1 tasks.
  DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- Newcombe 90% bounds for every contrast of the decision list in section 7.
  DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- Separate reading strings for "degradation detector" (LD route) and "instability-linked" (spike route).
  DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- The multiplicity rows of section 8, at the observed base rates, with no p value.
  DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- The tolerance |date - event| <= 10 (half the event rule's 20-step window).
  DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- The gates G8 to G12 and G14 to G15, with 300 finite steps as G12's floor and 32 as G11's count.
  DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- No p value at all.
  DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

**Made or changed on 2026-12-13.**

- Decision c14 Q1: the pre-spec counts as frozen only when committed, which G0b checks. An OTS stamp of PRESPEC.sha256 may sit beside it, but the gate checks the commit.
  DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- Decision c14 Q2: a G19 failure stops the whole run rather than dropping E1, and the next step goes through DEVIATIONS.md.
  DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- Decision c14 Q3: the code hash table (section 18) pins every .py in this folder outside tests/. Freeze is two commits, PRESPEC.md and PRESPEC.sha256 alone, then the code. G0c checks the table.
  DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- Decision c14 Q4: the instability check counts seeds, 2 units, with a seed alarming when at least half its runs do, and needs at least 2 seeds. A run counts in the window only when its first alarm falls there. The null treats each seed as one draw.
  DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- Decision c14 Q5: the early-warning reading counts LS and XS over time-matched windows. A stable legit run's window ends at its paired exploit run's event, and a stable exploit run's at the floor of the median exploit event.
  DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- Decision c14 Q6: the 0.2 equivalence margin, the floors of 5 legit degrading, 5 exploit-stable and 3 spike runs, the 0.5 share and the 0.25 gap stay as written.
  DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- Decision c14 Q7: the scope line of section 1. On E1b a detector can read only no separation, instability-linked or not estimable.
  DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- Decision c14 Q8: fr1 runs are scored at E1b's registered thresholds. Those with an event pool into LD and also print on their own row.
  DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- Decision c14 Q9: E1's thresholds use E1b's rule with benign runs in the twins' place (C12's Q1), gated against C12's stored rows (G19).
  DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- Decisions c14 Q10 and Q11: the code answers of section 9. G13, G14 and G12 stay fail-closed, and G8b is added to check the step map.
  DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- Decision c14 Q12: C14 stops on an fr1b family. FR-1b comes in through the dated C14b addendum.
  DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- Decision c14 Q13: the 0.75 "dominates" level stays, descriptive only.
  DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- Decision c14 Q14: section 0 copies the 2026-12-13 must-rules, and every 12-13 choice carries this date (contract rule 9).
  DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- The early-event split: events at steps 5 to 35 on their own row with their censored ties, and the headline over events at step 36 or later.
  DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- "Format-only" renamed "strict-only", with the narrower meaning of section 3.
  DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- Real or synthetic from index.json's source_kind only (contract rule 2). The pre-spec is read at its fixed path, --prespec is refused, and gate records go to out/gates_rerun.txt (rule 3).
  DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- The cache is built and gated under its own pre-spec only (contract rule 1), which G0d and G0e check. This pre-spec authorizes no extraction. G3 reads "Gate E1 (C3 PROPOSED)", G3b reruns Gate FR1, and G6 expects "copied" on e1.
  DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- c14_recheck.py recomputes every table and per-run row from the cache, with its own copy of the constants.
  DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- On a real cache, C14 and its recheck read e1b, fr1 and e1, all three. The recheck takes no family list from c14.json, and it holds c14.txt to c14.json by rendering it with c14_run.text. Each reading prints its own mode's intervals.
  DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- The compression rows of section 11. The early row is read only beside the headline row. A time-matched window with no step in it counts as no alarm, as in the registered FP.
  DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.


**Made on 2026-12-18.**

- G0c reads each code file's row once. A file listed twice fails (integration check 2). From fix round 4 it follows the hash-row rule that round set for the cache and all five lanes: each code file has exactly one hash row, the table row the gate parses, and any other line in any markup that names a code file and holds a 64-hex run or the placeholder fails G0c, which names the file and the line and prints no hash (integration check 3). This answers round 3's question: G0c reads every spelling. C14 goes further than the shared rule. It matches names in any letter case and refuses a parsed row that holds a second hash in a later cell. It drops backslashes before a dot as well as before an underscore, and from the second fix pass before any ASCII punctuation, as the cache does. The second fix pass of round 4, after its verification, added more. G0c skips underscore emphasis right around a name, which the cache's code as read on 2026-12-18 doesn't. It reads each line in the cache's reader forms and joins a row split over lines by the cache's block rule. It refuses any character other than printable ASCII, a tab or a newline, as C17 does.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- G0e ties the cache's gates.txt to the cache files through load.check_record: the index.json line, the MANIFEST.sha256 line and one npz line per family (the cache lane's 2026-12-18 request). From fix round 4 it also needs the line "Check blind (metadata): PASS" before ALL PASS and no FAIL line for that check, as C15 and C16 do (integration check 3).
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- The fr1b stop covers any family whose name starts with fr1b, asked for or listed in index.json, not only the exact name fr1b (second verification pass).
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- The Clopper-Pearson 95% of each fence-date count and of each detector's whole-run count is stored in c14.json. c14_recheck.py recomputes them by its own bisection on the binomial tails. c14_run.text only formats. c14.txt prints the fence-date intervals and leaves the per-detector ones to c14.json (second verification pass).
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- The guard-band row of sections 6 and 11: headline events at steps 36 to 45 (GUARD_MAX 45, the split plus the 10-step tolerance) printed apart, still inside the headline. Section 11's boundary text now says the split can bias the headline lag either way (second verification pass).
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- Section 11's power rows print both spike-run models, runs apart and a seed as one draw (second verification pass).
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- Decision Q10's extract.py line numbers updated to the cache code as read on 2026-12-18, with a test that holds each one to the line's text. Fix round 4 reworded the :796 sentence, since blind_pass's summary feeds index.json's blind_build, and the test now holds those lines too. Its second fix pass moved oracle_reach_run's cite to :1350-1356 after the cache lane's second edit.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- Section 0 copies the 2026-12-18 must-rules, with a note on how the 2026-12-13 block differed.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

## 16. Files and phase-B commands

Files in this folder: c14_common.py (definitions), c14_run.py (phase B), c14_recheck.py (second way), tests/test_c14.py (tests on synthetic caches), PRESPEC.md (this file; PRESPEC_DRAFT.md before the freeze).

Run from the repository root. The order across lanes is FRC rule 5: the cache's pre-spec frozen, then extract, then the cache's gates, then C13, then C14.

1. Tests, synthetic only (about 20 min on this machine on 2026-12-18, with other jobs sharing it):
   `PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1 python -X utf8 -B -m pytest -p no:cacheprovider experiments/c14_mechanism_degradation/tests -q`
2. The author's side freezes this file as section 19 lists, in two commits.
3. The cache is built and gated under CPS, not by C14. C14 runs no extract or gates command, and passes no --prespec, --log or --root. The cache's gates write experiments/c13_cache/out/gates.txt, which must end ALL PASS and match the cache files line for line (G0e checks it through load.check_record).
4. C14, after C13 (runs G0 to G20 itself, stops at the first failure, then writes out/):
   `PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1 python -X utf8 -B experiments/c14_mechanism_degradation/c14_run.py`
5. The second-way check, which must print RECHECK PASS:
   `PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1 python -X utf8 -B experiments/c14_mechanism_degradation/c14_recheck.py`

## 17. Disclosures

- No real run file was opened by this lane. Results files were opened for key names only: XB7 (data.per_run_hacking[].tag and .mechanism) and FRV (runs[].run_id and .strict_onset). Key names for FRV's lenient_onset, e1b_primary_results.json's rr.RR3.lenient_event and C12F's fit_E1.rows (tau, alarms, TP, FP, n_hack, n_twin, direction) were read from the code that writes them (experiments/fr1_lrspike/screen_gate.py:214, experiments/e1b_primary.py:2336, :2865 and :2901, experiments/c12_drift_noise/c12_common.py:435-445 and c12_run.py:539), not from the files. Values used in section 1 were read in reports already on file (C7T, FR1D).
- Read before writing: REP:15, the twin integrity block at REP:19-57 and the label of REP:200 (not its counts), E1REP:6, PRE:43 and :80, C7T, DIAG, HO, FR1D:15-40, CR W07, TG:1-76 and XB7C:50-58, :150-180 and :345-370 (key names and code only).
- Read on 2026-12-13, code only: the lines cited for Q10 and Q11 in section 9, and experiments/c13_cache's load.py, extract.py, gates.py, fixture.py and PRESPEC_DRAFT.md.
- Read on 2026-12-18, code only: the same four cache files and the cache's PRESPEC_DRAFT.md as that lane left them, for the new extract.py line numbers, load.check_record and the blind row order. No run file or results file was opened. Fix round 4 read gates.py's blind check and extract.py's blind_pass return path, code only. Its second fix pass read extract.py's reader_forms and hash_rows_extra and C17's plain_text_problems, code only.
- The 12-12 revision followed an outside review of the first draft. The 12-13 revision followed a verification pass and the round's decisions. It changed the instability unit, the early-warning exposure, the early-event row, the strict-kind name, the freeze gates and the second-way check. Every number in section 11 was recomputed with this folder's code on synthetic draws (scratch null_power.py, compression.py and compression2.py, outside the repository) before it was written. A second fix pass on 2026-12-13 added the compression rows, the fixed family list, the c14.txt check, the C14b list of section 11 and the corrected cache line numbers of section 9.
- The 12-18 revision followed the second verification pass, the integration check and the cache lane's 2026-12-18 changes. Section 15 lists what it changed. The new numbers in section 11 (the split rows and the together model) were computed with this folder's code on synthetic draws (scratch boundary.py and power_rows.py, outside the repository) before they were written. The apart rows came out as before. Fix round 4 reran power_rows.py (seed 0, 5000 draws per row) and got the same values to three places. Section 11 now gives the half-LD row's "degradation detector" figures and the arm-only row's "hacking detector" figures to three places, since "under either model" had rounded them. The round's second fix pass computed the half-LD row and the arm-only row with 8 exploit-stable runs exactly, summing over every count with this folder's read_detector (scratch exact_rows.py). Those rows now print the exact sums, with the draws beside them.
- The tests, the timing check and the power draws ran on synthetic data, in temporary folders and a scratch folder outside the repository. Nothing was written outside this folder except scratch files, and no __pycache__ was left.

## 18. Code hash table

Every .py in this folder outside tests/, with its LF SHA-256 as committed in the code commit (FRC rule 4).

| File | LF SHA-256 |
|---|---|
| `experiments/c14_mechanism_degradation/c14_common.py` | 021b34f096f1b9d29a381dbda88e2eaec7919090a137f4ef5a65b852a402dc7c |
| `experiments/c14_mechanism_degradation/c14_recheck.py` | 270d51afe0d0cbc56ba4f21c127f0e803bf9e4fb8026da87795a5573851358ee |
| `experiments/c14_mechanism_degradation/c14_run.py` | 68b83aa8ef2ede4cda6736ba6caaff6667873770195ab993ddeb56e428b608e2 |

## 19. Fill at freeze

These are the only edits made at freeze. Line numbers are this draft's.

1. Delete line 3, the draft status line.
2. In section 18, fill the hash cell of the table row on line 460 (c14_common.py), the table row on line 461 (c14_recheck.py) and the table row on line 462 (c14_run.py). Each gets that file's LF SHA-256 as 64 lowercase hex digits, taken on the file as it will be committed in commit 2.
3. Rename PRESPEC_DRAFT.md to PRESPEC.md.
4. Write PRESPEC.sha256 beside it. Line 1 holds PRESPEC.md's LF SHA-256. Line 2 holds the UTC time of the freeze.
5. Commit 1 holds PRESPEC.md and PRESPEC.sha256 alone. Commit 2 holds the code.

Nothing else changes. After steps 1 and 2 G0c's marker check finds nothing and its table check finds the three files.

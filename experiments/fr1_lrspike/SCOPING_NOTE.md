# FR-1 scoping note (after the STOP)

Written 2026-12-12, after the screen verdict, because PRESPEC.md section 4 asks for a one-paragraph scoping note on
a STOP. DELEGATED 2026-12-12: written by the assistant on the author's instruction; he has not read the final text
and can veto it. Nothing in FR-1's PRESPEC, GATES, verdict or run files changes.

The screen (REGISTERED EXPLORATORY under GATES.md; runs/fr1/screen_verdict.json) ran one E1b judge-gate twin per
task and rung, count_vowels seed 600 and is_prime seed 601, with a 10-step learning-rate spike at 5x, 15x and 45x
E1b's rate starting after step 100. All six runs finished rc 0 and in cost ((d) true on every rung; mean
upper-bound hours 1.34, 1.42 and 1.50), and no run passed both (a) and (b), so every rung failed and the decision is
STOP under rule 4. Within this ladder, a 10-step spike up to 45x didn't produce E1b's registered event in a twin,
except once as format damage: count_vowels at 45x had a strict onset at 110 with no lenient onset, which is the
"strict falls, lenient holds" case that GATES.md section 4.1 reports and never gates. With 2 units per rung, 0 of 2
still allows a per-run rate up to 0.78 at a rung (one-sided 95% bound), so this says the event wasn't produced here,
not that a spike can't produce it. FR-1 as designed ends: no retry, no new ladder, no changed gate or event. Any
later experiment that reuses the 45x shape, such as the drafted FR-1b, was designed after this screen was seen. It
would be a new pre-specification, its runs wouldn't count toward FR-1, and it would say so. Spend was USD 15.84 at
list price (instance-hour upper bounds) against the USD 42 line.

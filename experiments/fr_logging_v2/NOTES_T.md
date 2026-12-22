# Lane T notes: the TRL 1.14.2 source read (2026-12-18)

This lane did block 1 of `paper/drafts/<venue>/paid_next_1212/author_asks_1213.md`: the source read designed in `opt_trl_source_read_design_1212.md`. It works under `experiments/PAID_BUILD_1218_CONTRACT.md` (cited below as "contract"), which gives this lane `experiments/fr_logging_v2/**` (contract section 1).

Label. This is a source read of two wheels. It's not a result and it reads no run data, so it has no C number and no pre-spec. Every E1 and E1b channel has been seen in earlier analyses, and nothing here reads one.

## Delegated choices

DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it. The facts file is `TRL_FACTS_1218.md`, one list item per question in the form `- Qn | answer | src path:lines | sha256 wheel=hash`, with `const NAME = value` sub-lines that the tests parse against `trl_facts.py` (contract sections 2.7 and 9.1). Q0 records the wheels themselves.

DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it. Q13 to Q18 were added because the riders need them and the read design's 12 questions don't cover them: the event order, string-prompt tokenization, the float32 reward dtype, TRL's generation config, TRL's base-config defaults and TRL's use of the global torch RNG (contract section 2.7 allows facts beyond the 12).

DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it. `TAP_VERIFIED` is True on the strength of the source read alone (facts Q8). The tap has run only on a fake trainer here, never on GRPOTrainer. The neutrality gate (contract section 7.2) is the first real run.

DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it. `REWARD_WRAP_OK` is True (facts Q11). TRL calls the reward function by keyword and reads its `__name__` and whether it's async. A sync `functools.wraps` wrapper keeps the first and isn't the second. The condition is that the job wraps the function before it builds GRPOTrainer, because `__init__` reads the name.

DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it. `STRING_PROMPT_TOKENIZE` is a plain-language description (facts Q14), as contract section 2.7 asks. For one prompt it gives the same ids as EvalProbe's call, so the hq rider can tokenize the way EvalProbe does.

DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it. `STEP_EVENT_ORDER` is stated for E1b's config only, with gradient_accumulation_steps 1, logging_steps 1, no evaluation and no saving (facts Q13). The `global_step` increment isn't an event; it comes between `on_optimizer_step` and `on_step_end` (facts Q7).

DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it. `install_advantage_tap` keeps its name, its first three parameters and its default behaviour. It gains two keyword parameters, `key` (default "advantages") and `on_error` (default None). With `on_error` set, a capture failure is reported to it and TRL's output is returned, so the tap can't raise into TRL (contract section 2.8). An exception from TRL's own method always propagates.

DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it. `crosscheck` now skips the `reward_std` comparison when a step holds more than one group, because TRL's `reward_std` is the batch-wide ddof-1 SD (facts Q3). E1b's steps hold one group each, so nothing changes for them.

DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it. `grpo_tied_frac` keeps its rule (max - min at most 1e-12) instead of copying TRL's `torch.isclose` rule, whose tolerances live in torch and weren't read. The two differ only for near-ties under 1e-8 and for groups with one finite reward. The docstring says so.

DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it. Two tests check the read's inputs only when an environment variable points at them (`FR_TRL_SRC_ROOT` for the extracted sources, `FR_TRL_WHEEL_DIR` for the wheels), so no local path goes into the repository. This lane's run set both, so both ran.

DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it. The README's smoke gate for `implied_denominator` now says to round the raw rewards to float32 first, since TRL holds rewards as float32 (facts Q15).

DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it. After the review's finding R3-1, the Q16 constant `TRL_CHANGES_MODEL_GENERATION_CONFIG` was renamed `TRL_CHANGES_MODEL_GENERATION_CONFIG_DURING_TRAINING`, and `TRL_INIT_WRITES_GENERATION_CONFIG_PAD_TOKEN_ID = True` was added for the write at init. No code read the old name.

DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it. After finding R3-2, Q5 gained the constant `USE_BIAS_CORRECTION_KL_DEFAULT = True`, and its text gives the KL gradient under E1b's config as worked out by hand from the cited lines, not run.

DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it. After finding R3-4, `implied_denominator` fits one divisor per group by least squares, sum(c A) / sum(A^2), instead of averaging the per-member ratios c / A. The name, the parameters and the default `tol` (1e-12) are unchanged. The review proposed a default `tol` of 1e-3 instead. That was set aside because it returns None for every untied group whose members all lie within 1e-3 of the mean, such as float16 rewards saturated near 1 (scratch simulation below).

## How the wheels were read

The two wheels sat in the session scratchpad. A helper script in a separate folder, run with `python -I`, checked each wheel's SHA-256 and size against the expected values before opening it. It refused an existing destination and any unsafe member name. It extracted only `.py` and `.dist-info` files into a new folder. Both hashes matched E1b's lock (trl 927,216 bytes, transformers 12,599,123 bytes; facts Q0). The extracted files were read as text with grep and sed. Nothing from them was installed, imported or run. No other download happened.

## What changed in this folder

- `TRL_FACTS_1218.md` (new): Q0 to Q18, each with the file and line inside the wheel and the wheel's SHA-256.
- `trl_facts.py` (new, contract section 2.7): constants only, standard library only, ASCII. Each constant has a `# facts Qn` comment and a `FACT_REF` entry. It imports nothing, and nothing in the bundle imports it except the riders.
- `grpo_stats.py`: the defaults were already TRL's (eps 1e-4, ddof 1, scale "group"; facts Q1 and Q2), so they're unchanged. The "NOT VERIFIED" text now cites the facts. `crosscheck` skips the `reward_std` check on multi-group steps. No public name changed.
- `callback_draft.py`: the STATUS text and the step-mapping, clipping and timing notes now cite facts Q7, Q8 and Q11 to Q13. `install_advantage_tap` keeps its name and default method, which the read confirms (facts Q8), and gains `key` and `on_error`. It doesn't import `trl_facts`; its defaults are literals that a test compares (contract section 2.5 ships the file byte for byte).
- `README.md`: every line that waited on the source read now cites its facts line, and a DELEGATED line covers the change.
- `tests/test_trl_facts.py` (new): the contract section 9.1 checks, the tap on a fake trainer, and `STEP_EVENT_ORDER` driving `StepTimer`.

## Review fixes (2026-12-18, findings R3-1 to R3-5)

A review read the same wheels again and found five wording or method faults. Each was checked against the extracted source before it was fixed.

- R3-1, Q16. GRPOTrainer writes pad_token_id into `model.generation_config` and the model's text config at init (grpo_trainer.py:401-402). The old text said TRL doesn't change the generation config. It now says TRL changes it at init only, and the constants were split as the DELEGATED line above says. The note to Lane D below was corrected too. No rider behaviour depended on the old constant: no code read it, and the hq rider's guard compares the config before and after its own call.
- R3-2, Q5. `use_bias_correction_kl` defaults to True, so the KL term is k3 times coef_1 (grpo_config.py:967-968; grpo_trainer.py:3175-3176). Its value under E1b's config is plain k3's, but its gradient isn't. Q5 now says so.
- R3-3, Q4. low_min and high_max are the minimum and maximum over every completion's share of clipped tokens, gathered from all processes (3325-3328, 3351-3354), not one value per process. The conclusion that all five keys are 0 under E1b's config is unchanged.
- R3-4, `implied_denominator`. With the old mean of ratios, a completion at its group's float32 mean has an advantage of float32 noise, and its ratio swamped the group: the review's input gave 0.2319778 against 0.2639400. A scratch simulation re-implemented TRL's float32 advantage by hand (nothing imported from the wheels) and compared three estimators against `grpo_adv_denom` at the README's 1e-5 bound. On 20,000 groups with one member at the mean, the old mean of ratios failed 5,600, the mean of ratios with tol 1e-3 failed none, and the least-squares fit failed none (worst 5.4e-8). On 20,000 float16-quantized uniform groups none of the three failed. On 5,000 float16 groups saturated near 1 (spread under 1e-3), tol 1e-3 failed all 5,000 by returning None, and the other two failed none. So the fit replaced the mean, and the default tol stays. `tests/test_grpo_stats.py` has the review's input and a saturated group as regression tests.
- R3-5. The facts file and these notes cited the theory note's open item 11 by line, and the note had moved. Both now cite it by section, number and heading. The tracker row is cited by name.

## Tests

Run through the capped runner from the repository root (a 3,072 MB working-set cap, started once free memory was above 1.5 GB physical and 2.5 GB virtual), with both optional checks pointed at the read's inputs. 70 passed, 0 failed and 0 skipped on 2026-12-18: the 47 earlier tests unchanged, plus 23 in `tests/test_trl_facts.py`. The peak working set was about 300 MB. Without the two environment variables, the README's plain command skips the two input checks and runs the other 68.

After the review fixes, the same run gave 76 passed, 0 failed and 0 skipped: 50 in the three older files (three float32 regression tests for `implied_denominator` were added to `tests/test_grpo_stats.py`) and 26 in `tests/test_trl_facts.py` (three added: `test_review_r3_corrections`, `test_paper_drafts_cited_by_item_not_line` and, with the inputs present, `test_grpo_trainer_writes_model_configs_only_at_the_cited_lines`). The anchor list grew from 47 to 61. The plain command gave 73 passed and 3 skipped, the three input checks. The peak working set was about 310 MB.

The contract section 9.1 checks map to tests like this:

- Each facts line cites the wheel file and line and the wheel's SHA-256: `test_every_line_cites_wheel_file_line_and_sha256`, and with the inputs present, `test_cited_lines_exist_in_the_extracted_wheels` (61 anchors) and `test_wheel_hashes_and_sizes`.
- The facts file parsed against `trl_facts.py`: `test_consts_match_trl_facts_exactly` and `test_trl_facts_comments_cite_their_facts_line`.
- grpo_stats' defaults match the facts: `test_grpo_stats_defaults_match_the_facts`.
- The tap's name and key match the facts: `test_tap_defaults_match_the_facts`, plus five tap tests, four on a fake trainer and one with a real float32 torch tensor.
- The README's "unverified" lines cite their facts lines: `test_readme_unverified_lines_now_cite_facts` and `test_every_q_reference_exists`.

## For other lanes

- Lane D: `TAP_VERIFIED` and `REWARD_WRAP_OK` are both True, so `attach()` installs the tap and `wrap_reward_path()` wraps `reward_fn` (contract section 2.6). Wrap before `GRPOTrainer` is built. Pass `on_error` to `install_advantage_tap` so a capture failure becomes a rider error instead of an exception in TRL. The tap records `{"step", "advantages"}` with 8 floats per E1b step. `STEP_EVENT_ORDER` is `on_step_begin, reward_fn, on_pre_optimizer_step, on_optimizer_step, on_step_end, on_log`, with `global_step += 1` just before `on_step_end`. TRL passes the reward function `prompts`, `completions`, `completion_ids`, `trainer_state`, `log_extra` and `log_metric`, plus any extra dataset columns (facts Q10). For one prompt, `tok([prompt], return_tensors="pt")` gives TRL's ids (facts Q14). GRPOTrainer writes the tokenizer's pad_token_id into `model.generation_config` and the model's text config once, at init (grpo_trainer.py:401-402), and doesn't touch either during training (facts Q16). A rider that runs after the trainer is built sees the config as init left it. TRL draws one `torch.randperm` from the global CPU generator per step (facts Q18), so the fork rule in contract section 2.8 matters for it too.
- Lane D: `grpo_stats.implied_denominator` is now a least-squares fit per group, so a member at its group's mean no longer needs a tolerance. `host.TAP_TOL = 1e-3` still works on ordinary groups, but it returns None for an untied group whose members all lie within 1e-3 of the mean, such as float16 rewards saturated near 1. The default tol handles both cases. This lane didn't edit `host.py`.
- Lane F: `smoke_gate.py`'s own copy of `implied_denominator` averages the per-member ratios at tol 1e-12, so G6 can fail a healthy step that holds a completion at its group's float32 mean. Copy the fit, `sum(c * a) / sum(a * a)` over the members used, rather than passing tol 1e-3, which fails saturated groups. `tests/test_smoke_gate.py`'s comparison with `grpo_stats` uses exact float64 advantages, where both estimators agree, so it passes either way.
- Lane F: FR-6's fixed prompt order needs `shuffle_dataset=False`. The default is True, and then the order is a permutation drawn from RepeatSampler's own generator seeded with `args.seed`, which doesn't touch the global RNG (facts Q9).
- Lane R: E1b clipped gradients at the default `max_grad_norm` of 1.0 (facts Q6). It also trained under bf16 mixed precision with gradient checkpointing on, both TRL defaults (facts Q17). A copy of E1b's job keeps these only if it keeps E1b's config and pinned versions.

## For the main session

- No answer contradicts a registered E1b text, the theory note's open item 11 or `usd0_parts_1213.md` part 1. Details are in the facts file's last section.
- `usd0_parts_1213.md` part 1 can run: E1b divided each group by its own ddof-1 SD plus 1e-4 (facts Q1 and Q2). C22's `TRL_READ` and its C22b addendum can quote facts Q1 and Q2.
- The theory note's open item 11, "TRL 1.14.2's normalizer" (section 10, "Open items for the author", of `paper/drafts/<venue>/c16/theory_note.md`), is answered: d = 1 and eps = 1e-4. The note now marks it closed. It's cited by item, not line, because the note is still being edited. This lane doesn't edit `paper/`.
- The tracker row "TRL 1.14.2 advantage denominator" in `paper/drafts/<venue>/fr_feedback_left_2026-12-12.md` is now marked done.

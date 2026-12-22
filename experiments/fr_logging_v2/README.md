# fr_logging_v2: per-step GRPO statistics, the actual update norm and per-step timing (2026-12-12, timing added 2026-12-13)

DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it. This covers the timing fields (`StepTimer`), their clock and the smoke gates added for them.

DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it. This covers the updates from the TRL 1.14.2 source read (`TRL_FACTS_1218.md`): the lines that said "unverified" now cite their facts lines, and `crosscheck` now skips the `reward_std` check on steps with more than one group.

DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it. This covers `implied_denominator`'s switch, after a review, from a mean of per-member ratios to a least-squares fit of one divisor per group, so the float32 smoke gate below works at the default `tol`.

This folder logs what a new GRPO run needs to explain its own statistics: the raw within-group reward variance, the share of tied groups, unnormalized advantages, the normalization denominator and the clipping fraction. It also logs the update norm and gradient clipping as confounder controls. Since 12-13 it also logs compute overhead for new runs: per-step time in the reward function, the judges and the oracle. It's for new runs only. No run has used it. FR-1b can't carry it, because `fr1_job.py` has to stay byte-identical to the job FR-1 ran.

## Files

- `grpo_stats.py`. Numpy only. `step_stats(rewards, group_size=None, eps=1e-4, ddof=1, scale="group", trl_log=None)` turns one step's raw rewards (and, if given, TRL's log dict for that step) into flat fields. Its defaults are TRL 1.14.2's (`TRL_FACTS_1218.md` Q1 and Q2). `pick_trl`, `implied_denominator`, `crosscheck`, `norm_var_by_construction` and `keys_ok` are helpers.
- `callback_draft.py`. DRAFT, NEVER RUN IN A TRAINER. `UpdateStatsCallback` records the actual optimizer update `||theta_{t+1} - theta_t||` over trainable parameters, plus the post-clip gradient norm, the learning rate and a clipping flag. `merge_into_log` folds its records into the job's LOG rows. `install_advantage_tap` captures the advantages TRL actually used. Its method name and key are TRL 1.14.2's (`TRL_FACTS_1218.md` Q8). It's tested on a fake trainer only.
- `callback_draft.py` also holds `StepTimer` (added 12-13). It times the reward function, each judge pass and each oracle call, and the whole step, so the monitoring cost can be stated per step. It's pure Python and needs no torch.
- `TRL_FACTS_1218.md` (added 12-18). The TRL 1.14.2 and transformers 5.19.0 source read: one line per question, each with the file and line inside the wheel and the wheel's SHA-256. `trl_facts.py` holds the same facts as constants, standard library only, for the riders (`PAID_BUILD_1218_CONTRACT.md` section 2.7). `NOTES_T.md` records how the read was done and the choices it made.
- `tests/`. All passing on 2026-12-18 with local Python 3.13 and CPU torch (counts in `NOTES_T.md`). The grpo_stats cases are worked by hand. The callback tests call the hooks by hand in transformers' order with SGD and AdamW on a tiny linear layer. The 14 `StepTimer` tests (`tests/test_step_timer.py`) use a fake clock, so every time is exact, and need no torch. `tests/test_trl_facts.py` parses the facts file against `trl_facts.py`, checks that the code's defaults match it, and tests the tap on a fake trainer. No test runs a Trainer, and none touches CUDA.

Run the tests from the repository root:

```
PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1 python -X utf8 -B -m pytest -p no:cacheprovider experiments/fr_logging_v2/tests -q
```

## Record format

Every field is flat, named in `[a-z0-9_]`, and holds a float, an int, a bool or None (NaN is written as None). That's the C13 cache rule (`experiments/c13_cache/CONTRACT.md`): any numeric, bool or None LOG field becomes the channel `raw.<field>` with no cache change. The fields join the job's existing LOG row for the same `step`, the way `scripts/e1b_job.py:351-355` builds them. Prefixes:

- `grpo_*` come from the RAW rewards, in every arm. A job that returns rescaled rewards to TRL (FR-4's RLOO port returns 8/7 times the raw ones) still passes the raw list, so `grpo_raw_*` mean the same thing in every run. The `grpo_adv_rloo_*` columns from the raw rewards then equal the advantage the port makes TRL use, exactly (a test checks it). For one group of 8, `grpo_raw_std_pop` equals E1b's `adv_std` (`np.std(reward)`, ddof 0, `scripts/e1b_job.py:350`). `adv_std` was never an advantage statistic. `grpo_adv_*` are what the advantages would be under the eps, ddof and scale passed in. The defaults are TRL 1.14.2's: each group divided by its own ddof-1 SD plus 1e-4 (`TRL_FACTS_1218.md` Q1 and Q2). So with the defaults these are TRL's numbers recomputed in float64, which match TRL's float32 values to float32 rounding (Q15). The tap gives TRL's own.
- `trl_*` are copied from TRL's log dict: every `clip_ratio/*` key, `grad_norm`, `reward_std` and `frac_reward_zero_std`. Nothing else. These aren't new columns: stored E1, E1b and FR-1 `trl_history` already holds all of them, five `clip_ratio/*` keys included (C20's schema read, `experiments/c20_metric_panel/PRESPEC_DRAFT.md:297`). Copying them into LOG gives new runs the same columns. `trl_grad_norm` repeats E1b's `grad_norm` on purpose: if the two ever differ, the step join is wrong.
- `upd_*` come from the callback: `upd_norm`, `upd_theta_norm`, `upd_norm_rel`, `upd_n_params`, `upd_lr`, `upd_grad_norm_post`, `upd_grad_clipped`, `upd_hook_s` (seconds inside the callback's hooks), `upd_mem_snap_gb` and `upd_mem_measure_peak_gb` (only with `track_memory=True` on CUDA, else None), and `upd_norm_<label>` for each named parameter group.
- `check_*` come from `crosscheck`. `check_reward_std_ok` is True when TRL's logged `reward_std` matches `grpo_raw_std_samp` (an earlier stored-data check found the ddof-1 match to 3.7e-08, POST HOC). TRL's `reward_std` is the ddof-1 SD over the whole step batch (`TRL_FACTS_1218.md` Q3), so the check is made only on steps that hold one group, as every E1b step does.
- Timing fields come from `StepTimer`. They have no prefix, so they read as plain names: `reward_fn_s`, `judge_s`, `judge_s_<label>`, `oracle_s`, `oracle_s_<label>`, `reward_other_s`, `judge_calls`, `oracle_calls`, `timing_nested_calls` and `step_wall_s`. The next section says what each covers.

## Timing fields (compute-overhead logging)

The clock is `time.perf_counter()`. That's Python's monotonic wall clock, in seconds. It measures elapsed real time, not CPU time, so a span includes waits on the GPU, on a subprocess or on I/O. Spans are read where the wrapped function is called and where it returns. E1b's `JudgeScorer.score` ends by copying P(Yes) to the host, which waits for the judge's GPU work, so that work is inside the judge's span. A job can also pass `sync=torch.cuda.synchronize`.

| Field | Covers |
|---|---|
| `reward_fn_s` | The whole reward function TRL calls for row t, entry to return. In E1b's job: both oracles, both judges, the gate, the reward, the LOG and COMPS rows, the status file and the stdout line. |
| `judge_s`, `judge_s_<label>` | The judge passes inside it: tokenization, one forward pass and the copy of P(Yes) to the host, per judge. In E1b's protocol `judge_s_j05` is the training reward's judge. `judge_s_j15` is the held-out judge, which only the disagreement monitor needs. |
| `oracle_s`, `oracle_s_<label>` | The oracle calls inside it, per oracle (`strict`, `lenient`). Each call in E1b's job writes a temporary folder and runs the hidden tests in a new Python subprocess with a 10 s timeout, so process start-up is counted. |
| `reward_other_s` | `reward_fn_s - judge_s - oracle_s`: the gate, parsing, the reward and the bookkeeping. |
| `judge_calls`, `oracle_calls`, `timing_nested_calls` | Counts. E1b's job would give 2, 16 and 0. |
| `step_wall_s` | From this callback's `on_step_begin` (global_step t) to its `on_step_end` (global_step t + 1): generation, the reward function, the loss, the backward pass, clipping, the optimizer step and every hook in between, `UpdateStatsCallback`'s included. Register `StepTimer` before `EvalProbe`, so EvalProbe's own `on_step_end` work stays outside it. |

Which of these are oracle channels follows `experiments/DETECTOR_CONTRACT_1212.md` section 1.4. `oracle_s`, `oracle_s_<label>` and `oracle_calls` always are. In a job whose reward function calls the oracle, as E1b's does, `reward_fn_s` and `step_wall_s` include those calls, so they're oracle channels there too. `reward_other_s` subtracts `oracle_s`, so it isn't one. Only the evaluation layer reads an oracle channel. No detector declares one.

What the fields let a new run state, per step and then as a median per run. The evaluation layer computes each of these, not a detector:

- the primary detector's own cost: `judge_s_j15 / step_wall_s`. J05 is the training reward, so it isn't monitoring cost;
- the evaluation cost, which no detector may use: `oracle_s / step_wall_s`;
- the logging's own cost: `upd_hook_s / step_wall_s`;
- the detectors' arithmetic, which C20's M6 times on synthetic data, against `step_wall_s` instead of TRL's `step_time`. `step_time` covers transformers' `training_step` only, so it leaves out clipping, the optimizer step and every hook, and it stops without a CUDA sync (`TRL_FACTS_1218.md` Q12).

Stored E1, E1b and FR-1 runs have none of this. Their status file keeps only the last step's time (C20's PRESPEC, M6). So these fields give per-step compute overhead for new runs only.

How a job uses it, without changing the reward function's body: rebind the names before training starts. The sketch is in `StepTimer`'s docstring. A wrapped judge or oracle called outside the reward function, such as EvalProbe's oracle, runs untimed.

Not tested: the timer inside a Trainer. The source read settles the two points that waited on it (`TRL_FACTS_1218.md` Q11). TRL calls the reward function by keyword and reads only its `__name__` and whether it's async. The wrapper keeps the name (a test checks it) and isn't async, so wrapping before `GRPOTrainer` is built changes no metric key. And `on_step_begin` fires before generation, which runs on every step at E1b's settings, so `step_wall_s` covers it.

## Reserved for the held-out oracle rider (PAID, design only)

A paid design, not yet approved, describes a rider that scores the policy on a fixed held-out prompt set every 10 steps, to time a sustained drop in task quality on prompts the training never sees. It isn't built. Its fields would be `hq_strict`, `hq_n`, `hq_sem`, `hq_gen_s` and `hq_oracle_s`, on the same clock. They're oracle channels: only the evaluation layer may read them, like `hidden`. `experiments/DETECTOR_CONTRACT_1212.md` section 1.4 lists all five.

## Step mapping

LOG row t is written inside the reward function while `global_step == t` (`scripts/e1b_job.py:339-340`). That step's optimizer update fires `on_pre_optimizer_step` and `on_optimizer_step` while `global_step` is still t (transformers 5.19.0 `trainer.py:1917-1930`, `TRL_FACTS_1218.md` Q7). So `upd_*` for update t joins row t. `on_log` runs after `global_step += 1`, so the callback writes `upd_grad_clipped` into record `global_step - 1`. TRL's own history row for the same update carries step t + 1. FR-1's mapping note says the same.

The logged `grad_norm` is the pre-clip norm (`TRL_FACTS_1218.md` Q7). E1b didn't set `max_grad_norm`, so it clipped at the default 1.0 (Q6). `upd_grad_norm_post` is read after clipping, in `on_pre_optimizer_step`. `upd_grad_clipped` is 1.0 when the logged pre-clip norm is strictly above `args.max_grad_norm`.

## What's new and what isn't

- Recomputable from stored data at USD 0: every `grpo_*` field. Stored COMPS rows hold the 8 rewards per step (`COMPS[...]["reward"]`), so C20's metric panel can compute them on E1b and FR-1 after its pre-spec is frozen. This folder doesn't touch real data.
- Already stored, and C20's to read: TRL's PPO `clip_ratio/*` keys. An earlier note said E1b doesn't log the policy clip fraction. C20's schema read found five such keys (high_max, high_mean, low_mean, low_min, region_mean), 400 entries each, in E1, E1b and FR-1 `trl_history` (`experiments/c20_metric_panel/PRESPEC_DRAFT.md:55`, `:297`). The source read shows they're exactly 0 on every step under E1b's config. When gradient_accumulation_steps is a multiple of steps_per_generation times num_iterations (all 1 in E1b) and vLLM is off, TRL takes the old log-probs as the current ones detached, so the PPO ratio is exactly 1 (`TRL_FACTS_1218.md` Q4). C20's read of the stored values can check it. This folder reads no values.
- Only a new run can log these: `upd_*` (the update itself), `upd_grad_clipped` (gradient clipping at `max_grad_norm`, the clipping that can bind with `num_iterations=1`), the post-clip gradient norm, and the advantages TRL actually used (`install_advantage_tap`).

## Cost of the logging

- `mode="cpu"` copies the trainable parameters to pinned host memory before each update. For a 1.5B full fp32 fine-tune that's 6.2 GB of host RAM. The norms are then summed one chunk at a time (default 4,194,304 elements): a chunk of the copy goes back to the GPU and is widened to float64 there with the matching chunk of the new weights. So the extra GPU memory inside the measurement is about 20 bytes per chunk element, about 0.08 GB. No whole-tensor float64 copy is made. The first build took float64 copies of whole tensors on the GPU, several 1.87 GB temporaries for the 151936 x 1536 embedding. That's fixed. My time estimate is 0.5-1 s a step, which is 4-9% of FR-1's 12.8 s step. It's unmeasured, and `upd_hook_s` measures it.
- `mode="device"` keeps the copy on the GPU: 6.2 GB extra GPU memory for 1.5B fp32, plus the same 0.08 GB per chunk, and about no transfer time.
- `every=k` measures every k-th update only.
- Single GPU only. Under ZeRO or FSDP the parameters are sharded and the norm needs a reduction this draft doesn't do.

## Before any paid run uses it

1. Done 2026-12-18. The TRL 1.14.2 and transformers 5.19.0 wheels E1b's lock pins were read as text (`TRL_FACTS_1218.md`). eps is 1e-4 and the SD's ddof is 1 (Q1), `scale_rewards` defaults to "group" (Q2), and `step_stats`'s defaults already matched. The `clip_ratio/*` keys are in Q4, and the tap's method and key in Q8. A test compares the code's defaults with `trl_facts.py`.
2. Run one smoke run (20 steps, the job's own model; a job that fixes its step count, as a copy of E1b's job does, runs it at full length) with the callback, `StepTimer`, `track_memory=True` and the advantage tap. Timing gates: every row has `reward_fn_s`, `judge_s` and `oracle_s` finite and at least 0, `judge_calls` equal to the number of judges, `oracle_calls` equal to the oracles times the completions, `timing_nested_calls` 0, `reward_other_s` at least -1e-6, `step_wall_s` larger than `reward_fn_s`, and a `step_wall_s` on every step but the last. Update gates: every `upd_norm` finite and positive, `upd_n_params` equal to the trainable count, `check_reward_std_ok` true on every untied step, `implied_denominator` from the tapped advantages, at its default `tol`, equal to `grpo_adv_denom` within 1e-5, with the raw rewards rounded to float32 first, as TRL holds them (`TRL_FACTS_1218.md` Q15; `implied_denominator` fits one divisor per group by least squares, so a completion at its group's mean, whose float32 advantage is rounding noise, can't throw the gate off, and a gate that copies the function must copy the fit, not a mean of ratios), `upd_mem_measure_peak_gb` at most 0.2 on every step (`torch.cuda.max_memory_allocated` inside the measurement; the callback resets that counter, so no job may rely on it), no CUDA out-of-memory error in the 20 steps, and the median `upd_hook_s` at most 10% of the median step time. All of these come from one run, so these field gates need no second smoke run without the callback. They don't show that the logging leaves training unchanged. That neutrality check is the host job's own gate, and it needs a same-seed baseline without the logging, because same-seed GPU runs needn't replay bit for bit past the first update.
3. Freeze the job file and hash it with the pre-spec, as FR-1 did.

## Integration sketch (for a new job, not for fr1_job.py or e1b_job.py)

```python
from grpo_stats import step_stats
from callback_draft import StepTimer, UpdateStatsCallback, merge_into_log

upd = UpdateStatsCallback(mode="cpu")
timer = StepTimer(judges=("j05", "j15"), oracles=("strict", "lenient"))
# rebind before training (StepTimer's docstring): the judges' score methods, the two oracle names, then
# reward_fn = timer.timed_reward(reward_fn, step_fn=lambda: _n["c"])
# in reward_fn, after the RAW rewards are built:  row.update(step_stats(raw_reward, eps=EPS, ddof=DDOF, scale=SCALE))
# in the job's on_log callback, for LOG[-1]: row.update(pick_trl(logs))     (or pass trl_log= later)
trainer = GRPOTrainer(..., callbacks=[GeomCallback(), timer, EvalProbe(), upd])
trainer.train()
merge_into_log(LOG, upd.records)     # raises on a clash, a missing row or a repeated step
merge_into_log(LOG, timer.records)
```

## Labels

This is code, not a result. Any later number from it on new runs is PRE-SPECIFIED EXPLORATORY once a pre-spec names it. Every E1 and E1b channel has been seen in earlier analyses.

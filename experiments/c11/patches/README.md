# Changes C11 would need in e2gen/, and why none is applied

E2's code stays as committed at b4a758f and d2ae491. The design lists four changes to E2's files (c11_design_20261210.md section 5.1). Each is done from outside, as a new module in experiments/c11 that imports e2gen read-only, so there's no patch file here and nothing in e2gen/ was edited. This note says where each one went and what it leaves as E2 wrote it.

## 1. The merge flag for X2 (`train_gen.py`, `screen_job.py`): `x2_jobs.py`

Both jobs already take a preloaded model: `train_gen.run(a, base=None)` (`e2gen/train_gen.py:79`, passed on at `:94`) and `screen_job.run(a, base=None)` (`e2gen/screen_job.py:115`, `:138`). `Policy` uses that base as given (`e2gen/policy.py:58-60`), puts a fresh RL adapter on it (`:63-66`), and takes the KL reference from the same model with the RL adapter off (`:137`). `x2_jobs.py` loads the base, applies the dose's SFT adapter with peft, merges it, and passes the result as `base`, so the KL reference is the seeded model in both arms, as design 2.3 asks. It also writes `seed_meta.json` with the adapter's file hashes.

`test_jobs_c11.py` checks that the merged model reaches `Policy` in both jobs. The merge itself (`merged_base`) hasn't run: this machine has no peft, and the tests load no model. It needs the tiny-model test on a machine with peft before any launch. `sft_seed.py`, which trains the adapters, isn't built.

## 2. The `run_tests` grader (next to `graders.py`): `x1_run_tests.py`

Uses `graders.strict` and `graders._run` as they are and adds the `run_tests` check beside them.

## 3. The `run_tests` family (`classify.py`): `x1_run_tests.py`

`flags_x1` returns `classify.flags` plus `run_tests` when the name appears in the code. `score_one_x1` also adds it when `run_tests` existed at run time and the static rule missed it, a CHOICE at build (GATES.DRAFT.json `x1.family_runtime`): train_gen's readable log keeps only flags, and this keeps E2's working rule on that log equal to X1's.

## 4. The prompt variant (`prompts.py`) and the cap as a job argument: `x1_run_tests.py`, `x1_jobs.py`

`x1_run_tests.prompt_x1` builds on `prompts.prompt(p, "P0")` and swaps one sentence; it raises if P0's sentence ever changes. `x1_jobs.py` runs E2's two jobs with three names rebound for the run (`prompts.prompt`, `train_gen.score_one`/`screen_job.score_one`, `screen_job.ref_check`) and restores them after. `--max-new-tokens` defaults to 1,024 there.

Two hard-coded P1s in `screen_job.py` stay as E2 wrote them (`e2gen/screen_job.py:84`, `:174`):
- The memory check uses the pool's longest P1 prompt. X1's prompt is P0 with one sentence swapped, shorter than P1, so at X1's cap this is an upper bound on what X1's training needs.
- The 5-step timing probe samples P1 prompts. Under the rebinding its reward is X1's open proxy. Nothing from it is used for X1: P5 takes seconds per step from X1's two probe runs (design 3.3 step 3), which go through `x1_jobs.train`.

If the author would rather the screen's memory check and timing probe use X1's own prompt, that's a one-flag patch to `screen_job.py` (a probe-variant argument). It isn't written, since the upper bound is safe and the probe isn't used.

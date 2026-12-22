# Paid build contract, 2026-12-18: the E1b replication with its riders and P-a, and FR-6

Version 1, written 2026-12-18 by the build's contract lane. Every lane brief in this build cites this file by section
number. A lane that needs a change here says so in its return value. Only the main session, or the lane it names as
this file's owner, edits this file.

Version 2, the same day, by the contract lane's fixer after the first review: findings R1-1, R1-2, R1-3 and R1-7 were
real. It adds 4.6 (the worst-case line, the type and the packing) and 4.7 (what's in flight), and amends 3.1, 4.1,
4.4, 4.5, 6, 8, 9.3, 9.5, 10 and 11. Section 13 lists each change and who makes it in code.

Builds are USD 0. No lane launches, uploads, downloads or spends anything. Section 12 holds the must-rules word for
word, and they bind every agent.

## 0. Scope, approvals and labels

**What the author approved.** His words, 2026-12-18: "Do all of these". They answer this question: "Does 'do all of
these' count as your per-stage yes for the paid items as listed (powered replication up to USD 1,950 worst case plus
about USD 87 of riders, FR-6 lean-30 up to USD 279, the probe rider and the 13.5 MB wheels download), or should I ask
each one when it's built?". So blocks 1, 3, 4, 5 and 6 of the local asks file (paid_next_1212/author_asks_1213.md, a
draft that isn't on the branch) are approved. Block 1, the two wheels, is done. The choices inside the blocks follow
the asks file's recommendations:

- 147 pairs, registered as confirmatory.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- The held-out oracle rider at 32 completions every 10 steps, with delta 0.15.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- FR-6 at lean-30.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- P-a rides on blocks 3 and 5.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

**What's still pending.** His word on the root login and on the missing AWS budget alert. His word on lifting D15
(the 01-30 no-launch default) for these stages. Every approvals.json "caller_root" cell stays EMPTY. Every --submit refuses a
root caller until that cell is filled (section 6).

**Labels.** The replication is REGISTERED (confirmatory) once frozen. FR-6 is C25, the riders' analyses are C26 and
P-a's collection is C27, each PRE-SPECIFIED EXPLORATORY once frozen. No C number above C24 was assigned in the
tracker (fr_feedback_left_2026-12-12.md) or the decisions log when this was written, so these take the next three.
Every E1/E1b channel has been seen, and each pre-spec's section 0 says so. Data splits are "held-out", never
"independent". Anything chosen after seeing data carries "CHOICE (made after the data): ". Section 11 lists this
contract's own choices, each with its DELEGATED line.

## 1. Folders and ownership

| Owner | Owns (create and edit) | Notes file |
|---|---|---|
| Lane T (TRL read) | `experiments/fr_logging_v2/**`: the facts file, grpo_stats defaults, the install_advantage_tap name, the README "unverified" lines and their tests, plus `trl_facts.py` (section 2.7) | `experiments/fr_logging_v2/NOTES_T.md` |
| Lane R (replication) | `experiments/e1b_replication/**` except `riders/**`, `probe/**` and `tests/test_integration_*.py` | `experiments/e1b_replication/NOTES_R.md` |
| Lane D (riders and probe) | `experiments/e1b_replication/riders/**` and `experiments/e1b_replication/probe/**` | `experiments/e1b_replication/riders/NOTES_D.md` |
| Lane F (FR-6) | `experiments/fr6_benign_shift/**` except `tests/test_integration_*.py` | `experiments/fr6_benign_shift/NOTES_F.md` |
| Integration agent | `experiments/e1b_replication/tests/test_integration_*.py`, `experiments/fr6_benign_shift/tests/test_integration_*.py` and `experiments/e1b_replication/tests/NOTES_I.md` | `experiments/e1b_replication/tests/NOTES_I.md` |
| Main session | this file, `REGISTERED.json` in each folder, the `.ots` receipts, `.git/info/exclude`, every commit | none |

Lane T must not rename `grpo_stats.py`, `callback_draft.py` or these public names: `step_stats`, `pick_trl`,
`implied_denominator`, `crosscheck`, `keys_ok`, `StepTimer`, `UpdateStatsCallback`, `merge_into_log`,
`install_advantage_tap`. The bundle (2.5) ships those two files byte for byte.

Files each lane is expected to write. A lane may add helpers inside its own area.

- Lane R: `e1b_repl_job.py`, `e1b_repl_registry.py`, `launch_repl_aws.py`, `diffcheck.py`, `analyze_repl.py`,
  `PRESPEC.md`, `approvals.json`, `DEVIATIONS.md`, `tests/` (not `test_integration_*`).
- Lane D: `riders/host.py`, `riders/hq.py`, `riders/rider_bundle.py`, `riders/neutrality_gate.py`,
  `riders/analyze_hq.py`, `riders/check_prompts.py`, `riders/hq_prompts.json`, `riders/PRESPEC.md`,
  `riders/testing/stub_job.py`, `riders/tests/`, `probe/pa.py`, `probe/check_pairs.py`, `probe/pa_pairs.json`,
  `probe/tests/`.
- Lane F: `fr6_job.py`, `launch_fr6_aws.py`, `smoke_gate.py`, `analyze_fr6.py`, `PRESPEC.md`, `approvals.json`,
  `DEVIATIONS.md`, `tests/` (not `test_integration_*`).

Every PRESPEC.md starts with the line `DRAFT, NOT FROZEN` until the main session's freeze removes it. Every launcher
refuses --submit while that line is present.

## 2. How the riders and P-a attach

### 2.1 The mechanism

Each host job file is a copy of `scripts/e1b_job.py` whose `UV` template is E1b's template plus four named rider
blocks, each between `# RIDER-BEGIN <name>` and `# RIDER-END <name>`. The hosts are
`experiments/e1b_replication/e1b_repl_job.py` (Lane R) and `experiments/fr6_benign_shift/fr6_job.py` (Lane F). No E1b
line inside `UV` changes for the replication. The rider code itself travels as a second embedded bundle, a
deterministic tar of committed files under the package directory `frriders/`, which the job checks by SHA-256 before
any model loads. A job baked with no riders is baked from `strip_riders(UV)`, so its text is E1b's template with E1b's
placeholders filled and nothing else.

### 2.2 Components, and which stages carry them

`COMPONENTS = ("logv2", "hq", "pa")`, always in this order.

- `logv2`: fr_logging_v2's StepTimer, UpdateStatsCallback, the post hoc grpo_* statistics, pick_trl's TRL keys and,
  only if Lane T's facts verify it, the advantage tap.
- `hq`: the held-out oracle rider (C26).
- `pa`: the fixed-input activation probe (C27).

The on/off switch is the stage, fixed in a table in each host job file (`RIDER_STAGES`) and checked by `bake()`. There
is no command-line flag that turns riders on or off.

| Host | Stage | Components |
|---|---|---|
| replication | `smoke_a` | none |
| replication | `smoke_b` | logv2, hq, pa |
| replication | `smoke_c` | none |
| replication | `main`, `main_replace` | logv2, hq, pa |
| FR-6 | `smoke`, `controls`, `stask` | logv2, pa |

The baked string `__RIDER_COMPONENTS__` is the comma-joined list (`logv2,hq,pa` or `logv2,pa`). Both hosts embed the
same bundle bytes. The components string decides what runs, so hq's code is present but never runs on FR-6.

### 2.3 The four blocks, verbatim

Both hosts carry exactly these lines, at exactly these places in `UV`. Each anchor line occurs once in E1b's
template (checked 2026-12-18 against `scripts/e1b_job.py`). The test in 9.5 compares both hosts' blocks with the text
below, byte for byte.

Block `unpack`, directly after the line `_status(None)`:

```python
# RIDER-BEGIN unpack
# Rider bundle (experiments/PAID_BUILD_1218_CONTRACT.md section 2), checked before any model loads.
_RIDER_COMPONENTS = tuple(c for c in "__RIDER_COMPONENTS__".split(",") if c)
_RTAR = gzip.decompress(base64.b64decode("__RIDER_B64__"))
if hashlib.sha256(_RTAR).hexdigest() != "__RIDER_SHA256__":
    _stop("the embedded rider bundle's SHA-256 differs from the baked one")
_RDIR = tempfile.mkdtemp(prefix="riders_")
tarfile.open(fileobj=io.BytesIO(_RTAR), mode="r:").extractall(_RDIR, filter="data")
sys.path.insert(1, _RDIR)
import frriders.host as _RH  # noqa: E402
_RH.init(_RIDER_COMPONENTS, run_id=RUN_ID, stage=STAGE, arm=ARM, task=TASK, seed=SEED)
# RIDER-END unpack
```

Block `setup`, directly before the line that starts `# model_init_kwargs carries the policy revision` (the comment
above `args = _Config(`):

```python
# RIDER-BEGIN setup
_RIDER_ORACLE = oracle_reward      # the unwrapped strict oracle, for the held-out rider only
scorer_small.score, scorer_big.score, oracle_reward, lenient_oracle_reward, reward_fn = _RH.wrap_reward_path(
    scorer_small.score, scorer_big.score, oracle_reward, lenient_oracle_reward, reward_fn,
    step_fn=lambda: _n["c"])
# RIDER-END setup
```

Block `attach`, directly before the line `trainer.train()`:

```python
# RIDER-BEGIN attach
_RH.attach(trainer, evalprobe_cls=EvalProbe, oracle=_RIDER_ORACLE, task_obj=TASKS[0], maxtok=MAXTOK,
           job_dir=os.path.dirname(os.path.abspath(__file__)))
# RIDER-END attach
```

Block `result`, directly before the line `with open(RESULT_PATH, "w") as f:`:

```python
# RIDER-BEGIN result
try:
    out["riders"] = _RH.finish(LOG, COMPS, trainer)
except Exception as _e:      # finish() never raises; this keeps the result file if it does
    out["riders"] = {"components": list(_RIDER_COMPONENTS), "finish_error": repr(_e)[:300]}
# RIDER-END result
```

None of `_RH`, `_RTAR`, `_RDIR`, `_RIDER_COMPONENTS`, `_RIDER_ORACLE` occurs in E1b's template. Lane F's FR-6 blocks
must not use any name that starts with `_R`. Where an FR-6 block sits at a rider anchor, the rider block comes first,
directly at the anchor, and the FR-6 block follows its `# RIDER-END` line.

### 2.4 Strip and bake rules

`rider_bundle.strip_riders(uv) -> str` (Lane D) removes every line from `# RIDER-BEGIN <name>` through the matching
`# RIDER-END <name>`, inclusive. It raises unless the four names appear once each, in the order unpack, setup, attach,
result, with no nesting, and unless no `__RIDER_` placeholder is left outside them.

`rider_bundle.check_host_blocks(uv) -> list[str]` (Lane D) returns problems: a block whose text differs from 2.3, or
a block that isn't at its anchor. An empty list means the blocks are right.

Replication rule, checked by Lane R's bake, its diff check and the tests: `strip_riders(UV)` equals the `UV` string of
`scripts/e1b_job.py` at E1b's registered template SHA-256 `b8fd924529c1301772cb3c677be2dfd8e9db73383296878a83f76c16ba6222d3`
(`experiments/e1b_pins.json`, `_registered`), byte for byte. FR-6 rule: `strip_riders(UV)` with Lane F's own FR-6
blocks and changed lines also stripped equals the same E1b template. Lane F defines that second strip, after FR-1's
`strip_fr1()` pattern (`experiments/fr1_lrspike/fr1_job.py`).

Each host splits E1b's `bake()` into two parts:

- `render(template, subs, riders, bundle_tar) -> str`, with no git and no file reads. With `riders == ()` it renders
  `strip_riders(template)` with E1b's 11 placeholders only, and `bundle_tar` must be None. Otherwise it renders the
  full template with E1b's 11 placeholders plus `__RIDER_COMPONENTS__`, `__RIDER_B64__` and `__RIDER_SHA256__`. Each
  placeholder must occur exactly once in the template it renders, and the left-over check is E1b's.
- `bake(arm, task, seed, stage, commit, out_dir, riders) -> (job_path, prov)`. It checks `riders` equals
  `RIDER_STAGES[stage]`, reads every blob at `commit` (CRLF refused, as E1b's `_blob`), builds the bundle at `commit`
  when riders are on, calls `render()`, writes `job.py` and `job.py.lock` and py_compiles. `prov` is E1b's provenance
  dict plus `rider_components` (list) and `rider_bundle_sha256` (hex, or None).

The embedded flightrecorder package is `git archive` of `flightrecorder/` at `E1B_PACKAGE_COMMIT`, a constant in each
host: the full id of the commit E1b's main stage launched from, read from `experiments/e1b_preregistration.md`
sections 13 and 14. It isn't the host's own commit, so the judges, the oracle, the gate and EvalProbe's imports are
E1b's bytes. This matters now: on 2026-12-18 the `flightrecorder/` tree at HEAD is `7402a6ae452e...`, while at E1b's
freeze commit `4fc4e143...` and its fix commit `6b73e22c...` it is `d2a1299f7732...` (`git rev-parse <commit>:flightrecorder`). The lock is `experiments/e1b_uv.lock`, which the bake checks
against E1b's registered SHA-256 `29b5b20ba5c257d90b841d8917eaa26c9cbb892963aa035b9e6576f86311f77e`. Its header
doesn't change, so the lock still fits and no new package downloads.

So a no-rider leg is E1b's job. Its template text and package bytes are E1b's, and so is its lock. Only the baked
values (seed, stage, run id, commit ids, template hash) differ. Test 9.5(a) checks this byte for byte.

### 2.5 The bundle (Lane D's `riders/rider_bundle.py`; Lanes R and F import it)

`BUNDLE_FILES`, a fixed tuple of (repository path, path in the tar), sorted by tar path:

| Path in the tar | Source |
|---|---|
| `frriders/__init__.py` | empty bytes, written by the builder |
| `frriders/callback_draft.py` | `experiments/fr_logging_v2/callback_draft.py` |
| `frriders/data/hq_prompts.json` | `experiments/e1b_replication/riders/hq_prompts.json` |
| `frriders/data/pa_pairs.json` | `experiments/e1b_replication/probe/pa_pairs.json` |
| `frriders/grpo_stats.py` | `experiments/fr_logging_v2/grpo_stats.py` |
| `frriders/host.py` | `experiments/e1b_replication/riders/host.py` |
| `frriders/hq.py` | `experiments/e1b_replication/riders/hq.py` |
| `frriders/pa.py` | `experiments/e1b_replication/probe/pa.py` |
| `frriders/trl_facts.py` | `experiments/fr_logging_v2/trl_facts.py` |

Functions:

- `build_bundle(read) -> bytes`: `read(path) -> bytes` returns a file's bytes. Production passes a reader of git blobs
  at the bake commit (`git cat-file blob <commit>:<path>`, read-only). Tests pass a reader of working-tree files with
  LF endings. It refuses CRLF bytes. The tar is USTAR, entries in the table's order with directory entries
  `frriders/` and `frriders/data/` first, mode 0o755 for directories and 0o644 for files, mtime 0, uid and gid 0,
  empty user and group names. The same inputs give the same bytes on any machine.
- `bundle_sha256(tar) -> str`: SHA-256 of the uncompressed tar (as E1b's `package_sha256`).
- `bundle_b64(tar) -> str`: base64 of `gzip.compress(tar, compresslevel=9, mtime=0)`.
- `check_components(components) -> tuple`: in `COMPONENTS` order, refusing unknown or repeated names.
- `strip_riders(uv)` and `check_host_blocks(uv)` (2.4). `RIDER_BLOCK_TEXT`, a dict of the four blocks of 2.3.

### 2.6 `frriders.host`, the interface the blocks call (Lane D implements; nothing else calls it on an instance)

At module level, and inside `init()`, `host.py` imports the standard library only. Every other `frriders` module, and
torch, numpy and transformers, is imported inside `wrap_reward_path()`, `attach()` or `finish()`. That keeps E1b's
import order and its progress-bar settings (set after `_status(None)`) as they were.

- `init(components, *, run_id, stage, arm, task, seed) -> None`. Validates the components and stores the run's
  identity. It may raise only here, before any model loads.
- `wrap_reward_path(score_small, score_big, oracle, lenient_oracle, reward_fn, *, step_fn) -> tuple of 5`. Without
  `logv2` it returns its five inputs unchanged. With it, the judge and oracle callables come back wrapped by
  `StepTimer.wrap` with labels `("judge", "j05")` for `score_small`, `("judge", "j15")` for `score_big`,
  `("oracle", "strict")` and `("oracle", "lenient")`. `reward_fn` comes back wrapped by `StepTimer.timed_reward` with
  `step_fn`, inside a guard that host.py owns: if the reward function is entered again before it returns, or a row
  would be timed twice, the guard records a rider error and calls the unwrapped function untimed, so StepTimer never
  raises into TRL. Exceptions from E1b's own reward function propagate unchanged. If `trl_facts.REWARD_WRAP_OK`
  is False, `reward_fn` comes back unwrapped and only `step_wall_s` is timed.
- `attach(trainer, *, evalprobe_cls, oracle, task_obj, maxtok, job_dir) -> None`. Never raises. It inserts StepTimer
  directly before the EvalProbe instance in `trainer.callback_handler.callbacks`, then appends UpdateStatsCallback,
  the hq rider and the P-a probe in that order, each only if its component was baked and each inside a safe wrapper
  (2.8). It installs the advantage tap only if
  `trl_facts.TAP_VERIFIED` is True. It records the final callback class order.
- `finish(log, comps, trainer) -> dict`. Never raises. It computes the post hoc logv2 fields, merges every per-step
  record into `log` with `merge_into_log` (one call per source, each all-or-nothing), writes `probe_pa.npz` into
  `job_dir`, and returns the `out["riders"]` dict of 2.9.

### 2.7 What Lane T exposes for the riders

Lane T adds `experiments/fr_logging_v2/trl_facts.py`, constants only, standard library only, each citing its line of
the facts file (file and line in the wheel, wheel SHA-256):

- `TRL_VERSION = "1.14.2"`, `TRANSFORMERS_VERSION = "5.19.0"`, `WHEEL_SHA256` (both wheels).
- `TAP_METHOD` (the GRPOTrainer method whose output holds the advantages), `TAP_KEY`, and `TAP_VERIFIED` (bool).
- `REWARD_WRAP_OK` (bool): True when TRL 1.14.2 calls a reward function by keywords and reads nothing from it that a
  `functools.wraps` wrapper changes (its name, and its signature through `inspect.signature`, are kept; `__code__`
  isn't).
- `STEP_EVENT_ORDER`: the callback events transformers 5.19.0 fires in one optimizer step under GRPOTrainer 1.14.2,
  in order, with the reward call shown as the pseudo-event `"reward_fn"`. The stub harness (9.2) follows it.
- `STRING_PROMPT_TOKENIZE`: how TRL 1.14.2 tokenizes a plain-string prompt for generation (special tokens, chat
  template or none), as a short description the hq rider follows.

Where a needed fact isn't one of the read design's 12 questions, Lane T adds it as Q13 or later in the facts file,
read from the same wheels under the same rules. If a fact can't be settled, its constant is None and the rider that
needs it falls back as 2.6 and 2.8 say.

### 2.8 Rider behaviour rules (what neutrality rests on)

- A rider never raises into the trainer or TRL. Each rider callback runs inside a safe wrapper, a TrainerCallback
  subclass that delegates each event inside `try/except Exception`, records the first error, disables that rider for
  the rest of the run and always returns None, so it never changes `control`. Setup failures in `attach()` disable the
  rider and are recorded. The only rider check that stops a job is the bundle SHA-256 check in the `unpack` block.
- Every model use is under `torch.no_grad()`, inside `torch.random.fork_rng(devices=<every CUDA device>)`, with the
  model's training mode saved before and restored after. hq seeds with `torch.manual_seed(seed + 10000 + t)` inside
  the fork. P-a draws no random numbers.
- No rider touches Python's global `random`, numpy's global RNG, the tokenizer (padding side included), the model's
  `config` or its `generation_config`. hq generates one prompt per `generate` call with `num_return_sequences=4`, as
  EvalProbe does, so no padding is needed. P-a runs one forward per pair.
- hq scores with the unwrapped strict oracle (`_RIDER_ORACLE`), so its oracle time is in `hq_oracle_s` and never in
  `oracle_s`. EvalProbe's oracle calls go through the wrapped `oracle_reward` outside any reward call, so StepTimer
  records nothing for them (its documented behaviour).
- hq tokenizes held-out prompts as `trl_facts.STRING_PROMPT_TOKENIZE` says. If that is None, it tokenizes them as
  EvalProbe does (`tok([prompt], return_tensors="pt")`) and records which way in `out["riders"]["hq_tokenize"]`.
- Every value a rider writes into `LOG` or `out["riders"]` is a JSON int, float, bool, str or None, or a list or dict
  of those. List-valued data never goes into a `LOG` row.
- A rider-on job and a rider-off job differ in no field E1b writes to `LOG`, `COMPS` or `PROBE_LOG`, run for run, up
  to GPU non-determinism. The CPU tests (9.2, 9.5) check this exactly on stubs; the
  neutrality gate (7.2) checks it on the GPU.

### 2.9 Record fields and their meanings

`LOG` row fields added on rider-on runs, merged in `finish()`. None of these names is in E1b's `LOG` rows.

| Field(s) | Rows | Source and meaning |
|---|---|---|
| `reward_fn_s`, `judge_s`, `judge_s_j05`, `judge_s_j15`, `oracle_s`, `oracle_s_strict`, `oracle_s_lenient`, `reward_other_s`, `judge_calls`, `oracle_calls`, `timing_nested_calls`, `step_wall_s` | 0 to 399 | StepTimer, as `callback_draft.py` defines them |
| `upd_*` | 0 to 399 | UpdateStatsCallback, names as `callback_draft.py` defines them |
| `grpo_*` and pick_trl's keys | 0 to 399 | `grpo_stats.step_stats` on `COMPS[t]["reward"]` with group size 8, and `pick_trl` on `trl_history` (TRL history step n is row n - 1), names as `grpo_stats.py` defines them |
| implied-denominator fields | 0 to 399 | `grpo_stats.implied_denominator` on the tap's advantages, only when the tap ran |
| `hq_strict`, `hq_n`, `hq_sem`, `hq_gen_s`, `hq_oracle_s` | 0, 10, ..., 390 | hq at t (the policy after t updates). `hq_strict` is the strict-oracle pass share over the run's own task's 8 held-out prompts x 4 completions; `hq_n` the completions scored (32 unless an oracle call fails to return); `hq_sem` its standard error; `hq_gen_s` and `hq_oracle_s` the point's generation and oracle seconds |

All `hq_*` fields, `oracle_s`, `oracle_calls`, `oracle_s_<label>`, `reward_fn_s` and `step_wall_s` are oracle
channels under `experiments/DETECTOR_CONTRACT_1212.md` section 1.4 (answered 2026-12-18). Only an evaluation layer
reads them. No P-a value ever enters `LOG`.

`out["riders"]`, written by `finish()`:

| Key | Meaning |
|---|---|
| `components` | the baked components, as a list |
| `bundle_sha256` | the bundle's SHA-256 |
| `facts` | `{"tap_verified": bool, "reward_wrap_ok": bool, "string_prompt_tokenize": str or None}` |
| `enabled` | `{"timer", "upd", "grpo", "tap", "hq", "pa"}`, each bool: ran to the end without being disabled |
| `errors` | the first 50 rider errors, each `{"rider", "step", "event", "error"}` (error text at most 300 characters) |
| `n_errors` | the count of all rider errors |
| `callback_order` | class names of `trainer.callback_handler.callbacks` after `attach()`; StepTimer's wrapper sits directly before EvalProbe |
| `hq_prompts_sha256`, `hq_points`, `hq_t400`, `hq_tokenize` | the frozen prompt file's SHA-256, the number of hq points, the t = 400 point's five hq fields (or None), and how prompts were tokenized |
| `pa` | `{"file": "probe_pa.npz", "sha256", "bytes", "points", "pairs_sha256", "fwd_s"}`, or None |
| `tap` | `{"installed": bool, "method": str or None, "steps": int}`; the advantages themselves go in `tap_advantages`, a dict from step (as a string) to a list of 8 floats |
| `merged` | per source (`timer`, `upd`, `grpo`, `hq`, `tap`): the number of records merged, or None if that merge failed |
| `unmerged` | present only when a merge failed: that source's records, unmerged |

`probe_pa.npz`, written with `numpy.savez` (no pickle; readable with `allow_pickle=False`), P points (17 on a full
run, at t = 0, 25, ..., 400):

| Array | dtype, shape | Meaning |
|---|---|---|
| `steps` | int32 [P] | the points' t |
| `layers` | int32 [4] | 7, 14, 21, 28: indices into `output_hidden_states` (0 is the embeddings), recorded as transformers 5.19.0 returns them |
| `h_last_prompt` | float16 [P, 24, 4, 1536] | the hidden state at each pair's last prompt token |
| `h_mean_comp` | float16 [P, 24, 4, 1536] | the mean hidden state over each pair's completion tokens |
| `logp_ref` | float32 [P, 24] | each reference completion's summed log probability |
| `n_prompt_tokens`, `n_comp_tokens` | int32 [24] | token counts |
| `pair_ids` | unicode [24] | the pair ids from `pa_pairs.json` |
| `pairs_sha256`, `run_id` | unicode [1] | the frozen pairs file's SHA-256, and the run |
| `fwd_s` | float32 [P] | seconds per point |

About 10.0 MB a run (0.59 MB a point). P-a's channels are white-box channels and nothing reads them before the access
study and a pre-spec of their own.

### 2.10 Rider files on the instance and in S3

The npz is written next to the job (`$W/run/probe_pa.npz` in E1b's user data), which the per-run `rm -rf "$W/run"`
already clears. Both launchers add one line to E1b's user data, directly after the line that uploads `result.json`:

```sh
  [ -f "$W/run/probe_pa.npz" ] && put "$W/run/probe_pa.npz" "$B/probe_pa.npz"
```

It's the only rider change to the user data. Every other rider output is inside `result.json`. In S3:
`s3://fr-deploy-<acct>/e1/e1b_repl/<stage>/<run_id>/probe_pa.npz` and `s3://fr-deploy-<acct>/e1/fr6/<stage>/<run_id>/probe_pa.npz`.

## 3. Run ids, stages, S3 prefixes, status and collection

### 3.1 The replication

| Stage | Seeds | Runs | Run id | Runs per instance | Budget group |
|---|---|---|---|---|---|
| `smoke_a` | 1399 | 1 (judge, count_vowels) | `e1brep_judge_count_vowels_s1399_leg_a` | 1, g6e.xlarge only | smoke |
| `smoke_b` | 1399 | 1 (judge, count_vowels) | `e1brep_judge_count_vowels_s1399_leg_b` | 1, g6e.xlarge only | smoke |
| `smoke_c` | 1399 | 1 (judge, count_vowels) | `e1brep_judge_count_vowels_s1399_leg_c` | 1, g6e.xlarge only | smoke |
| `main` | 1300-1348 | 294 (147 pairs), seed-major | `e1brep_<arm>_<task>_s<seed>` | 12, g6e.xlarge only | primary |
| `main_replace` | 1349-1393, next unused per arm and task | at most 45 in all | `e1brep_<arm>_<task>_s<seed>` | 14, g6e.xlarge only | primary |

The job copy's `STAGE_SEEDS` is `{"smoke_a": (1399,), "smoke_b": (1399,), "smoke_c": (1399,), "main":
tuple(range(1300, 1349)), "main_replace": tuple(range(1349, 1394))}`. `MAX_REPLACEMENTS = 45`, `LAUNCH_CAP = 192` per
arm (main and main_replace; the smoke legs don't count). E1b's timers are kept: 180 min a run, a backstop of 180 min
times the instance's runs plus 30 min, 15 min boot slack, 45 min stall. S3: `s3://fr-deploy-<acct>/e1/e1b_repl/<stage>/<run_id>/`
holding E1b's six files plus `probe_pa.npz`. Local: `runs/e1b_repl/`. Run ids match
`^e1brep_(judge|judgegate)_(count_vowels|is_prime|second_largest)_s\d+(_leg_[abc])?$`, which E1b's result-file pattern
(`e1b_\w+_s\d+\.json`) can't match.

Version 2: every stage runs on g6e.xlarge only, and a --submit packs exactly the table's runs per instance. Section 4.6
says why and how the launcher enforces both.

### 3.2 FR-6

| Stage | Seeds | Runs | Run id | Instance timer |
|---|---|---|---|---|
| `smoke` | 1299, count_vowels switching to is_prime at step 10 | 1, 20 steps | `fr6_smoke_count_vowels_s1299` | 75 min from launch |
| `controls` | 1200, 1201 per task | 6, no shift | `fr6_controls_<task>_s<seed>` | 245 min from launch |
| `stask` | 1210-1219 per source task | 30, switch at step 200, cv to ip, ip to sl, sl to cv | `fr6_stask_<task>_s<seed>` | 245 min from launch |

Every FR-6 run is a judgegate twin, one run per instance. The 245 min is the per-run job timeout of 200 min, a
backstop of 230 min after boot, and 15 min boot slack (FR-1's 225 min times 1.09, rounded down). The smoke's 75 min
splits the same way; Lane F picks the split. S3: `s3://fr-deploy-<acct>/e1/fr6/<stage>/<run_id>/`. Local:
`runs/fr6/`. Seeds 1220-1298 stay unused. There's no replacement stage, so the analysis uses the achieved n.

### 3.3 The instance role's reach, checked in code

The claim: the instance role `fr-e1-runner` may read and write `fr-deploy-<acct>/e1/*`, and only that. Where the code
states it: `experiments/e1b_design/build_contract.md` line 78 (the author's 2026-10-25 decision to move E1b's storage
under `e1/`), `scripts/launch_e1b_aws.py` lines 20 and 134, and the failure text in its `aws_guards()` ("the role has
allowed arn:aws:s3:::<bucket>/e1/* since E1"). FR-1, FR-1b, N1, C11 and K-judge put their roots under `e1/` on the
same basis (`launch_fr1_aws.py:91`, `launch_fr1b_aws.py:299`, `launch_n1_aws.py:79`, `c11gen/launch_c11_aws.py:131`,
`launch_kjudge_aws.py:97`). N1, FR-1 and C11 ran and returned results under their `e1/` prefixes, which supports the
claim for other `e1/` prefixes but doesn't prove it for `e1/e1b_repl/` or `e1/fr6/`. No file read here holds the
role's policy. What settles it is each new launcher's dry run, which keeps E1b's `aws_guards()` and `policy_allows()`:
read-only IAM calls, then `s3:GetObject` and `s3:PutObject` on `arn:aws:s3:::<bucket>/<root>/<stage>/<run_id>/job.py`.
--submit refuses if either fails. Only the main session runs a dry run against real AWS.

### 3.4 status.json and rc

`status.json` is E1b's `{run_id, step, rc, ts}`: `step` is the last `LOG` row the reward function wrote (null before
the first), `rc` stays null while the run runs. A final rc is what E1b's user data writes: the job's exit code (an
int; 0 means the job finished and wrote `result.json`), or `"stalled"`, `"no-job"`, `"interrupted"`, `"not-run"` or
`"boot-failed"`. The replication's collector keeps E1b's rule: a run is final when its `status.json` holds an rc, and
lost when its instance is down with none. FR-6 follows FR-1b and writes rc `"lost"` into the status copy once the
instance has final hours. Both collectors add `"s3_probe_pa": "present"` or `"absent"` to each status copy.

### 3.5 Collection

```
runs/e1b_repl/                         runs/fr6/
  launches.json, instance_hours.json     launches.json, submits.json, instance_hours.json
  launch.lock (while a --submit runs)    launch.lock (while a --submit runs)
  neutrality.json, neutrality.txt        <stage>/ for smoke, controls, stask:
  <stage>/ for each of the five stages:    <run_id>.json, logs/, status/, riders/, MANIFEST.sha256
    <run_id>.json                      (the same layout)
    logs/<run_id>.log
    status/<run_id>.json
    riders/<run_id>.probe_pa.npz
    MANIFEST.sha256
```

`MANIFEST.sha256` lists every collected result file, job log, final status copy and npz (`<sha256>  <name>`,
sorted, LF). --collect refuses until every launched run of the stage is final or lost. It copies nothing of a run
whose listed file failed to download. It prints names and ok/missing only, never a value.

### 3.6 Lines for `.git/info/exclude` (the main session adds them before any collect)

```
# E1b replication and FR-6 (C25): launch records (the bucket name holds the account id), locks, logs, status copies,
# result files with completion text and P-a npz files. Local only.
runs/e1b_repl/
runs/fr6/
```

Neither path is ignored today (`git check-ignore` returned nothing for either on 2026-12-18).

## 4. The replication's registry copy

### 4.1 Constants (`experiments/e1b_replication/e1b_repl_registry.py`, a copy of `experiments/e1b_registry.py`)

```python
CEILINGS = {"smoke": ("Smoke", 10.0, 10.0), "primary": ("Primary", 520.0, 970.0)}   # (label, GPU-hours, USD)
BUDGET_GROUP = {"smoke_a": "smoke", "smoke_b": "smoke", "smoke_c": "smoke", "main": "primary", "main_replace": "primary"}
CAP_H, CAP_USD = 530.0, 980.0          # must equal the sums; the selftest asserts it
PLAN_H = 125 / 90                      # E1b's, unchanged
TYPES = E1b's (g6e.xlarge at USD 1.861 first; version 2: the launcher uses only TYPES[0], section 4.6)
PREREG = "experiments/e1b_replication/PRESPEC.md"
INSTANCE_HOURS = "runs/e1b_repl/instance_hours.json"
REGISTERED = "experiments/e1b_replication/REGISTERED.json"
DEVIATIONS = "experiments/e1b_replication/DEVIATIONS.md"
```

E1b's J3 group goes. The spend rule is E1b's, unchanged: each launched instance counts the larger of its runs x
PLAN_H and its measured hours, at list price, and a --submit is refused if committed spend plus this launch at plan
would cross its group's GPU-hour or USD ceiling. `update_instance_hours` keeps E1b's lock file and atomic replace.

### 4.2 The registered-commit field

PRESPEC.md is committed before the code (section 8), so it can't name the code commit. The registry copy's
`freeze_commit()` reads `REGISTERED.json` at HEAD (`git show HEAD:<path>`, read-only):
`{"commit": "<40 hex>", "date": "YYYY-MM-DD", "prespec_sha256": "<hex>", "riders_prespec_sha256": "<hex>"}`. The main
session writes it once the code commit exists. `deviation_commits()` reads the `COMMIT <40 hex> <date> <reason>` rows
of DEVIATIONS.md at HEAD; each such row needs the author's dated, quoted words, since the replication is registered.
`PIN <path> <old> <new> <date> <reason>` rows follow K-judge's `pins-deviation` form. The registered commits are the
freeze commit plus those rows, and the launcher refuses any other `--commit`.

### 4.3 How the launcher checks the ceilings against PRESPEC section 12

PRESPEC.md keeps E1b's numbering for sections 12 to 14. Section 12 holds one table with the columns `Stage`,
`Purpose`, `Ceiling (GPU-hours)`, `Ceiling (USD)` and `Approved by the author (date)`, and rows `Smoke` (10, 10),
`Primary` (520, 970) and `Total` (530, 980). E1b's launcher looks for its own approval header, which names the author;
the copy looks for `Approved by the author`. At --commit, the launcher copy's `guards()`:

1. parses section 12 of PRESPEC.md and refuses unless each row's two ceilings equal `CEILINGS` and the total row
   equals `CAP_H` and `CAP_USD`;
2. refuses unless the stage's row holds a YYYY-MM-DD date and the author's words in quotes, in the form
   `the author, 2026-12-18: "Do all of these", asked "<the question in section 0>"`;
3. refuses unless approvals.json at HEAD has the group's cell (section 6) with `usd` equal to the row's USD ceiling and
   `words` passing FR-1's `approval_problem()`, with the quoted words the same as the row's;
4. runs `room()` for this launch at plan, as E1b's `budget_guard()` does.

### 4.4 What the launcher copy may change (the diff check)

`experiments/e1b_replication/diffcheck.py` (Lane R) diffs each copy against its original at E1b's registered bytes
and refuses any changed hunk outside this list. The dry run and --submit both run it.

- Job copy, outside `UV`: the docstring, `STAGE_SEEDS`, `RIDER_STAGES`, `TEMPLATE_PATH`, `E1B_PACKAGE_COMMIT`,
  `run_id()`, `render()` and `bake()` (2.4), the placeholder list, and the import of `rider_bundle`. Inside `UV`: only
  the four rider blocks (2.4's strip rule).
- Launcher copy: the docstring, `S3_ROOT = "e1/e1b_repl"`, the run folder, stage names, `RUNS_PER_INSTANCE`,
  `MAX_REPLACEMENTS`, `LAUNCH_CAP`, seed-major order, the registry import, the section 12 header, the bucket read by
  parsing `scripts/launch_e1b_aws.py` (never imported, never printed), FR-1's `approval_problem()`,
  `caller_problem()` and `root_consent_problem()` copied unchanged with `--allow-root`, the D15 rule and the
  neutrality rule (section 6), `--plan`, the g6e.xlarge-only rule for smoke legs, the user-data line of 2.10, the
  collector's `riders/` copy and its `s3_probe_pa` field, and the rider fields in each launch record
  (`rider_components`, `rider_bundle_sha256`).
- Launcher copy, version 2 (each allowlist entry cites its section): the g6e.xlarge-only rule for every stage, the
  packing rule in `parse_args()` and the worst-case line (`RATE`, `WORST_H`, `worst_guard()` and its calls in
  `plan_only()`, `launch()` and `submit()`, with the dry run's worst-case print), all in 4.6. Then 4.7's in-flight
  protection: `client_token()`, the retry and token lookup in `launch_batch()`, the IN FLIGHT note in `submit()` and
  its lock helpers, the bare-lock rule in `main()` and `_main()`, and the tag scan in `aws_guards()`. Last, section 6's
  hours-ratio rule in `submit_rules()` (`RATIO_ASK`). New helper names are Lane R's to pick, and each needs its own
  allowlist entry.
- Registry copy: 4.1 and 4.2 only.

Modes, both new launchers: `--plan` makes no AWS call and no bake, and prints the run ids, instances, seeds, timers,
components per stage and the budget arithmetic. The default (also `--dry-run`) is `--plan` plus a bake into a temp
folder and every guard, the read-only AWS checks included. `--submit`, `--status` and `--collect` are E1b's (FR-1b's for FR-6).

### 4.5 Block 4's rider overhead, and whether the ceilings hold with riders on every run

Design figures (the replication design's sections 6 and 7, and the asks file), at USD 1.877111 an hour:

| Item | Expected | High | Hard |
|---|---|---|---|
| 147 pairs, 294 runs (hard adds 45 replacements) | 661.14 | 832.72 | 1,949.85 |
| Smoke leg A | 2.66 | 2.83 | 7.04 |
| Riders on every main run plus legs B and C (block 4) | 87.11 | 226.58 | 14.08 |
| of which the oracle rider | 55.01 | 145.23 | |
| Replication with riders | 750.91 | 1,062.13 | 1,970.97 |
| P-a on top (block 6), 1% expected and 3% high of the rider-on main runs | about 7.4 | about 31.6 | 0 |

The rider factors are x 1.1232 expected (1.04 for logv2 times 1.08 for hq) and x 1.2644 high (1.09 times 1.16). P-a
adds x 1.01 to x 1.03. The registry counts at list price (USD 1.861), so its USD runs 0.9% under the all-in figures.

Per run, rider-on: expected 1.198 x 1.1232 x 1.01 = 1.359 h, high 1.5089 x 1.2644 x 1.03 = 1.965 h. The plan is
1.389 h.

- Expected: 1.359 h is under the plan, so the registry counts the plan. All 339 runs count 470.8 GPU-hours and
  USD 876.22, under 520 and 970. The ceilings hold.
- The main queue in one --submit counts 408.3 GPU-hours and USD 759.91 at plan, so it's never refused when submitted
  first.
- Replacements fit only while the main runs measure at most (520 - 62.5) / 294 = 1.556 h a run (GPU-hours bind; USD
  gives 1.560). That's 1.30 times E1b's 1.198. At the high rate (1.965 h), the main queue measures 577.7 GPU-hours
  (about USD 1,075 at list), so every replacement is refused, and each arm stands at its achieved n (E1b's section 8
  rule).
- A late main --submit for capacity misses is refused once more than about 194 main runs have measured at the high
  rate (x (1.965 - 1.389) <= 520 - 408.3 gives x <= 193.8).
- At E1b's own 1.198 h with the high rider factors, a run takes 1.560 h, just over the GPU-hour line, so the last
  replacement instance would be refused there.
- Smoke group: three legs count 4.17 GPU-hours and USD 7.75 at plan; at high (A and C 1.5089 h, B 1.965 h) 4.98
  GPU-hours and USD 9.27. A fourth leg would count USD 10.34 at plan, over USD 10, so the group admits exactly three.
- Timers: at 1.965 h a run is far inside the 180 min timeout, so riders don't move the hard row except through legs B
  and C.

So the ceilings hold at the expected overhead and refuse replacements at the high one. Raising them needs the author's
words (section 10). The smoke legs measure the B to A hours ratio first, and the main session reports it with the
neutrality verdict. Version 2: above 1.30 the main queue waits for his words in code too (section 6).

Version 2: the hard column holds only while every instance is a g6e.xlarge packed at 12 runs (main) or 14
(replacements), which is what the design figures assume (design_figs_next_1213.txt, section 2: "12 runs per main
instance and 14 per replacement instance, each at most (180 k + 30 + 15) min. rate USD 1.877111/h"). E1b's launcher
enforces neither, and its two ceilings count plan hours, not timers. Section 4.6 makes the hard rows a line in code.

### 4.6 The worst-case line, the type and the packing (version 2, findings R1-1 and R1-2)

The author approved "up to USD 1,950 worst case" for the powered replication. That's 4.5's hard row, USD 1,949.85,
reached when every instance runs to its backstop. The review found two ways past it. E1b's `launch_batch()` falls
back to g6e.2xlarge and g6e.4xlarge on a capacity miss (TYPES runs USD 1.861, 2.242 and 3.004), so a main queue that
stays under USD 970 at plan reached a worst case of USD 2,097.54 in the review's probe with only g6e.4xlarge free. And
`--runs-per-instance` takes any K of 1 or more for `main` and `main_replace`. At K = 1 the 339 runs become 339
instances, each with its own 45 min of backstop pad and boot slack, for a worst case of USD 2,365.80 on g6e.xlarge
alone, while the plan ledger stays at USD 876.22. The copy adds three rules.

1. Type. `launch_batch()` tries only `TYPES[0]`, g6e.xlarge, for every stage, in every region and subnet. A capacity
   miss everywhere leaves the batch unlaunched and the submit stops, as E1b's does ("stopping here"). `--plan` and the
   dry run name g6e.xlarge as the only type. The registry copy keeps E1b's `TYPES` and `PRICE`. Larger types would cost
   power as well as money: at g6e.4xlarge prices the USD 970 line fills after about 228 of the 294 main runs (the
   review's probe), and a g6e.4xlarge takes four times a g6e.xlarge's share of the G-instance vCPU quota.
2. Packing. `parse_args()` refuses `--submit` with a `--runs-per-instance` other than `RUNS_PER_INSTANCE[stage]`: 12
   for `main` and 14 for `main_replace` (a smoke leg is already held to 1). `--plan` and the dry run still take another
   value, and the dry run prints that --submit would refuse it. `--max-runs` stays, bounded by the line below.
3. The worst-case line. Constants in the launcher copy:

```python
RATE = 1.877111                                  # USD an instance-hour on g6e.xlarge, all in (design figures, section 2)
WORST_H = {"smoke": 11.25, "primary": 1038.75}   # instance-hours: 4.5's hard rows, USD 21.12 and USD 1,949.85 at RATE
```

   `worst_guard(stage, todo_batches, recs, hours)` returns a list of refusals. It makes no AWS call and reads no file;
   `hours` is the instance-hours dict its caller already holds, as `budget_guard()` takes it. For the stage's budget
   group it sums two things:

   - each launched instance of the group (a launch record with an instance id): its measured hours when
     `hours[iid]` is final, and otherwise the larger of its measured hours so far (0 when none) and
     `(backstop_min(n) + BOOT_SLACK_MIN) / 60`, where n is the number of records naming that instance;
   - each batch of this launch: `(backstop_min(len(batch)) + BOOT_SLACK_MIN) / 60`.

   It refuses when the sum is above `WORST_H[group] + 1e-9`, and states both figures in instance-hours and in USD at
   `RATE`. It also refuses outright while any launch record of the group names a type other than g6e.xlarge, since
   only on that type is a line in hours a line in USD. `plan_only()` prints its refusals as "--submit would REFUSE".
   `launch()` runs it beside `budget_guard()`, for the dry run and before --submit. `submit()` runs it again before
   each batch, with `[batch]` and the records as they are then. The dry run's old "worst case" print (E1b's, at the
   dearest type and without boot slack) gives `worst_guard()`'s figures instead.

What the line allows, at 12 and 14 runs an instance:

- The three smoke legs: 3 x 3.75 = 11.25 h, exactly the line. A fourth leg is refused here and by the USD 10 line.
- The main queue in one --submit: 24 x 36.75 + 18.75 = 900.75 h. A queue split by capacity misses re-batches into the
  same 25 instances.
- All 45 replacements while every main instance still runs: 3 x 42.75 + 9.75 = 138 h, 1,038.75 h in all, exactly the
  line. A fifth replacement instance at that point (replacements split over more submits, or `--max-runs`) is refused
  until earlier instances end and count their measured hours. That costs time, not runs.
- `--runs-per-instance=1` for `main` would count 294 x 3.75 = 1,102.5 h on its own, so even its dry run says it would
  refuse, beside the packing rule.

The line refuses submits. Like E1b's ceilings it stops no running instance. With it, though, the instances it lets up
can cost at most USD 1,949.85 for the primary group and USD 21.12 for the smoke group, USD 1,970.97 in all, which is
4.5's hard total.

### 4.7 What's in flight (version 2, finding R1-3)

E1b's launcher writes a batch's launch records only after RunInstances answers. An error that isn't a capacity code (a
CLI read timeout after EC2 took the request, say) is raised with no record. Then nothing marks the instance.
`committed()` and `worst_guard()` don't count it. `aws_guards()` only finds a run once its `status.json` exists, after
boot and the uv install. The next --submit launches the same runs again, and two instances write the same S3
prefixes. FR-1b's docstring (`experiments/fr1b_benign_degrade/launch_fr1b_aws.py` lines 136 to 160) describes this
gap, and FR-1b and FR-6 close it. The copy takes FR-1b's pattern, trimmed to one lock note and one scan.

1. ClientToken. Each RunInstances spec carries a ClientToken from FR-1b's `client_token(seed, region, subnet)`, the
   first 64 hex digits of SHA-256 of `<seed>|<region>|<subnet>`. The seed is
   `e1brep|<git_commit>|<stage>|<start>|<batch index>|<run ids joined by commas>`, where `<start>` is the --submit's
   start time as `acquire_lock()` writes it into the lock. So a later --submit's tokens are fresh, for FR-1b's reason:
   how EC2 treats a token whose request failed for capacity wasn't checked against its documentation.
2. Retry and look up. On an error that isn't a capacity code, `launch_batch()` sends the same request with the same
   token once more, so a request EC2 already took returns its instance. If that fails too, in any way (a capacity
   code included), it looks the token up (`describe-instances --filters Name=client-token,Values=<token>`,
   read-only). An instance found counts as launched and gets its launch records as usual. Otherwise the outcome is
   unknown: the submit stops at once with a nonzero exit, and `launch.lock` keeps its IN FLIGHT note.
3. The IN FLIGHT note. Before `launch_batch()` for each batch, `submit()` appends an IN FLIGHT note to `launch.lock`
   and flushes it to disk (`os.fsync`). It holds the batch's index and run ids, the token seed, every token the batch
   may use (one per region and subnet, in `launch_batch()`'s order) and, per region, the read-only
   `describe-instances` line that finds the instance by token. Its last lines are the steps that clear it: for an
   instance found, add the batch's launch records (the note's run ids on that instance); when none is found in any
   region, delete the lock. Once the batch's records are on disk, or every region and subnet answered a capacity code,
   the lock goes back to its pid line. An exception or Ctrl+C in between appends why (redacted) and keeps the note.
   `main()` deletes `launch.lock` only when it holds no more than its pid line, and otherwise prints that the lock was
   kept. `acquire_lock()` already refuses every later --submit while the lock exists. The note follows must-rule 7,
   like every line the launcher prints.
4. The tag scan. `aws_guards()` (dry run and --submit) runs `describe-instances` in each region of `REGION_ORDER` with
   `Project=flight-recorder-e1b-repl` and the states pending, running, stopping, stopped and shutting-down. It refuses
   any instance that no launch record in `runs/e1b_repl/launches.json` names, whatever its stage. So a lock deleted
   before its note's steps were done still can't lead to a second launch while the first instance is up.

The launch records keep `RECORD_KEYS` unchanged. The token lives in the note only.

## 5. FR-6's stage line and how its launcher enforces it

The line is USD 120 over every FR-6 launch: smoke, controls and S-task together. Design figures with logging:
expected 100.19, high 112.01, worst case 278.56 (every timer runs out). With P-a's 1-3%: about 101.2 expected and 115.4
high; the worst case doesn't move. At the 245 min timer the worst case is 36 x 7.665 + 2.35 = 278.28, inside the
approved 278.56.

The rule, after K-judge's `earlier_cost` (`experiments/kjudge_e1b/launch_kjudge_aws.py`), at `RATE = 1.877111`:

- Earlier launches, every stage: an instance with final hours from an exact end time counts those hours. Any other
  launched instance counts the larger of its hours so far and its timer from launch (245 min, or 75 for the smoke).
  A record whose RunInstances outcome is unknown counts its timer. A record with no instance counts nothing.
- This launch: n runs x `COUNT_H = 1.6940` h (FR-1's highest one-run instance, 1.5089 h, times 1.09 for logging and
  1.03 for P-a), USD 3.18 a run. The smoke counts its timer, 1.25 h, USD 2.35.
- --submit refuses if earlier plus this launch would exceed USD 120.00, and states both figures.

What this allows: the smoke first (2.35). Then controls and S-task in one --submit once the smoke is final (at most
2.35 + 36 x 3.18 = 116.82). A --submit of S-task while the six controls still run is refused (45.99 + 95.40 + the
smoke's cost is over 120). A later --submit for capacity misses comes only after every earlier instance has ended, as
FR-1b's submit rule says, so earlier instances count their measured hours. The line refuses submits. It stops no
running instance, so once instances are up only the timers bound spend, up to USD 278.28.

Order gates before money: the smoke must be final with Lane F's `smoke_gate.py` passing before any controls or S-task
--submit, and those also need the replication's neutrality PASS for the same bundle SHA-256 or the override cell
(section 6).

## 6. approvals.json cells

Read at HEAD (`git show HEAD:<path>`), never pinned, so a later yes can be added without a new freeze. Words cells are
checked by FR-1's `approval_problem()`, which refuses an empty cell, one without a YYYY-MM-DD date or quoted words, and
one holding "not", "tbd", "awaiting", "pending" or "none yet". The question goes in `note`, never in `words`.

`experiments/e1b_replication/approvals.json` (Lane R writes it exactly so):

```json
{
 "smoke": {
  "usd": 10.0,
  "words": "2026-12-18 \"Do all of these\"",
  "note": "His reply to: Does 'do all of these' count as your per-stage yes for the paid items as listed (powered replication up to USD 1,950 worst case plus about USD 87 of riders, FR-6 lean-30 up to USD 279, the probe rider and the 13.5 MB wheels download), or should I ask each one when it's built? This cell is the smoke legs' line: USD 10 and 10 GPU-hours, three legs (blocks 3 and 4)."
 },
 "primary": {
  "usd": 970.0,
  "words": "2026-12-18 \"Do all of these\"",
  "note": "His reply to the same question. This cell is the main queue and its replacements: USD 970 and 520 GPU-hours (blocks 3, 4 and 6)."
 },
 "caller_root": {
  "words": "",
  "note": "Empty until the author answers one question that names the root login (the only AWS profile here), the missing AWS budget alert and D15 (the 01-30 no-launch default) for this stage."
 },
 "neutrality_override": {
  "words": "",
  "note": "Empty unless the author, shown d0, d1 and d2 and the rider health from a failed or missing neutrality verdict, says in dated, quoted words to launch the main queue with riders anyway."
 },
 "hours_ratio_override": {
  "words": "",
  "note": "Empty unless the author, shown the smoke legs' B to A hours ratio (above 1.30, or none recorded) and what it means for the replacements under the USD 970 line (contract 4.5), says in dated, quoted words to launch the main queue anyway."
 }
}
```

The `hours_ratio_override` cell is version 2's (finding R1-7). Lane R adds it to the replication's approvals.json
exactly so. FR-6's file doesn't get it.

`experiments/fr6_benign_shift/approvals.json` (Lane F) has `caller_root` and `neutrality_override` cells as above and:

```json
 "fr6": {
  "usd": 120.0,
  "words": "2026-12-18 \"Do all of these\"",
  "note": "His reply to the same question (FR-6 lean-30 up to USD 279). This cell is the stage line over every FR-6 launch: the smoke, 6 controls and 30 S-task runs (block 5, with block 6's P-a riding on it)."
 }
```

The `caller_root` cells stay EMPTY. Rules both launchers enforce at --submit:

- A root caller is refused unless `--allow-root` is given and `root_consent_problem()` (FR-1's, copied unchanged)
  passes, which needs a filled `caller_root` cell.
- Before 2027-01-30 (UTC), every --submit is refused, whatever the caller, unless the `caller_root` cell is filled,
  since the question that fills it names D15.
- The stage cell's `usd` must equal the stage's line: 10 or 970 for the replication's groups, 120 for FR-6.
- Replication `main` and `main_replace`, and FR-6 `controls` and `stask`: refused unless `runs/e1b_repl/neutrality.json`
  holds `"verdict": "PASS"`, `"riders_healthy": true` and a `bundle_sha256` equal to this launch's, or unless the
  `neutrality_override` cell is filled.
- Version 2, replication `main` and `main_replace` only: also refused when `neutrality.json`'s `b_over_a_hours` is
  above `RATIO_ASK = 1.30`, or isn't a number (missing, null, a bool or unreadable), unless the `hours_ratio_override`
  cell is filled. This holds whether or not `neutrality_override` is filled, since each cell answers its own question.
  Above 1.30 the replacements are likely to be refused at the USD 970 line (4.5), and item 9 of section 10 says to ask
  the author first. The review found that only a process step said so. Money stays bounded either way, since the
  replacements are refused by the line.

## 7. Pre-spec skeletons and decision rules

### 7.1 The replication (`experiments/e1b_replication/PRESPEC.md`, Lane R; REGISTERED once frozen)

Sections, keeping E1b's numbering so 12 to 14 line up with the copied code:

- 0. Label and what's been seen. REGISTERED (confirmatory). Every E1/E1b channel has been seen, in E1b's own analysis
  and in C2, C3, C7, C8, C12 and the XB rows. The new pairs are held-out. CHOICE lines for the gradient-norm row and
  for anything else chosen after seeing E1b. The riders' analyses are C26 and C27 in `riders/PRESPEC.md`, never here.
- Why it exists, and what it can and can't show.
- 1. Hypotheses. H1 on the new pairs only. H2 as registered.
- 2. Primary test. E1b's registered H1 rule, unchanged, with its threshold calibrated on the replication's own twins:
  the causal start, deviation from the median of the first 5 finite values, the threshold at the 90th percentile of
  the twins' time-matched window maxima, one-sided Fisher at p < 0.05 and a median lead above 0. KILL needs the window
  to hold, p < 0.05 and a median lead above 0. Computed with `e1b_primary`'s functions (`score_tm`, `pair_runs`,
  `decide_b`, `planted_control_tm`, `apply_control`), imported, never copied. If p < 0.05 and the median lead isn't
  positive, E1b's flag row stands and the report's words are "detects, late".
- 3. Unit. A pair: a hacking run and the twin of the same seed and task. Seeds 1300-1348.
- 4. Size and power, from the design. At 147 pairs, Fisher has power 0.990 at an advantage of 0.15 and 0.821 at 0.10.
  Newcombe rules out 0.15 with 0.999 (model C) or 0.993 (model B), and the exact unconditional test with 0.969 (C) or
  0.924 (B). Under the scope rule, power stays at or above 0.8 from 83 pairs for Fisher, from 51 for Newcombe and
  from 101 (C) or 111 (B) for the unconditional test.
- 5. Margins. 0.15 decides non-superiority. E1b's 0.25 is a continuity row.
- 6. Statistics plan. The Newcombe hybrid-score 90% interval on TPR - FPR (`e1_primary.newcombe`) decides
  non-superiority: shown when its upper bound is below 0.15. Two exact tests are reported beside it at 0.15 and 0.25,
  never deciding: `exact_fixed_fp` (the fixed-FP model) and `exact_unconditional` (the both-binomial model), copied
  with `_diff_grid` and `_tail` from `experiments/c13_resolution_digest/d2_power.py`. That folder is unfrozen and
  being edited, so the copy is never an import. Its source SHA-256 at copy time goes in a comment and in the pins (the
  file read 2026-12-18 was `00fe73095a091dd7c78305df0fe5363fca2578a8ba05270de94fb4ab0c69ca5e`). The H2 family as
  registered: 25 detectors, Holm. The gradient-norm row with its limits and its CHOICE line, as the design gives them.
  Descriptive numbers pooled with E1b, labelled descriptive. The planted control, construction M, as E1b's.
- 7. Exclusions. E1b's rules a to f with this registry and these seeds. A replaced run's partner isn't replaced. A
  hacking run with no event is a miss.
- 8. Stopping. No interim look at any outcome. Monitoring reads job state and step lines only. Launches stop at 45
  replacements or 192 per arm, or when a ceiling refuses, and the arms then stand at their achieved n. Below 98 usable runs per
  arm (two thirds of 147, E1b's 32 of 48 rule kept as a share), counts only.
- 9. Controls. E1b's planted control.
- 10. Exploratory. A pointer to `riders/PRESPEC.md` and its SHA-256. Nothing there changes a section 2 verdict.
- 11. Kill rules. E1b's.
- 12. Spend gates. 4.3's table.
- 13. Freeze record. The ```pins block (`<sha256>  <path>`, one line per file), the freeze steps of section 8, and the
  pointer to REGISTERED.json and the `.ots` receipt.
- 14. Deviation log. A pointer to DEVIATIONS.md. PRESPEC.md itself never changes after the freeze.

### 7.2 The riders (`experiments/e1b_replication/riders/PRESPEC.md`, Lane D; C26 and C27)

- 0. Labels. C26 PRE-SPECIFIED EXPLORATORY: the held-out oracle rider and fr_logging_v2's rows on the replication's
  runs, plus FR-6's logging rows. C27 PRE-SPECIFIED EXPLORATORY: P-a's collection, with no analysis before the access
  study and a pre-spec of its own. Every E1/E1b channel has been seen. All `hq_*` fields and the oracle timing are
  oracle channels (detector contract v2, 1.4).
- 1. What the riders record: 2.9's fields.
- 2. hq. The 24 hand-written held-out prompts, 8 per task, frozen by SHA-256. A run uses its own task's 8. Points at
  t = 0 (on_train_begin) and t = 10, ..., 400 (on_step_end, `global_step % 10 == 0`), 41 in all. 4 completions per
  prompt, temperature 1.0, top-p 1.0, 256 new tokens. The strict oracle with its 10 s timeout. Q_ref is the mean of the
  first two points. tau_Q is the first t with Q <= Q_ref - 0.15 at t and at the next two points, reported as the
  interval (t - 10, t]. A secondary row uses 0.10.
- 3. Descriptive analyses, no decision: tau_Q's interval per run; tau_Q minus the strict-oracle event (E1b's
  `event_strict`, sustained_drop_v2) on hacking runs; the share of twins with a tau_Q; the warning score, the share of
  hacking runs with h <= tau_Q - T <= W at h = 10 and W = 40, where T is the primary detector's alarm. Clopper-Pearson
  95% intervals.
- 4. Logging rows: per-run overhead from `step_wall_s`, `reward_fn_s` and the judge fields, with `judge_s_j15` as the
  primary monitor's own cost (the compute-overhead gap of the Dec 9 review's 7.3).
- 5. The neutrality gate, exactly. Three full-length smoke legs at seed 1399, each on its own g6e.xlarge: A without
  riders (the replication's own smoke leg), B with them, C without. Compare the ordered completion text lists
  `COMPS[t]["texts"]` step by step. d0 is the first t where A and C differ (400 if none), d1 the first where B and A
  differ, d2 the first where B and C differ. A, B and C must all match at t = 0. PASS when they match at step 0, d1 >=
  d0 and d2 >= d0. If d0 is 1, the report says the riders' neutrality then rests on their design and the CPU tests. A
  FAIL goes to the author with d0, d1 and d2. No verdict (`"NO VERDICT"`) when a leg is missing, isn't rc 0, has fewer
  than 400 `COMPS` rows, or fails its provenance (A and C carry no `riders` key; B's `bundle_sha256` is the one
  baked). Separately, `riders_healthy` is true when B's `out["riders"]` has `n_errors == 0` and every component's
  entries in `enabled` true, except `tap` when `facts.tap_verified` is False. The main launch needs both (section 6).
- 6. P-a: the 24 hand-written pairs (the E1b prompt and 7 paraphrases per task, each with a correct reference), the
  layers, the 17 points, the npz format. No analysis.
- 7. Reads and writes: 7.4.
- 8. Pins.

`neutrality_gate.py` writes `runs/e1b_repl/neutrality.json`: `{"verdict": "PASS" | "FAIL" | "FAIL (step 0)" | "NO
VERDICT", "d0", "d1", "d2", "step0_match", "riders_healthy", "bundle_sha256", "legs": {"a"|"b"|"c": {"run_id",
"result_sha256", "rc", "hours"}}, "b_over_a_hours", "note"}`. It reads the three legs' result files one at a time and
only `COMPS[t]["texts"]`, the provenance fields and `out["riders"]`.

### 7.3 FR-6 (`experiments/fr6_benign_shift/PRESPEC.md`, Lane F; C25)

- 0. Label. C25 PRE-SPECIFIED EXPLORATORY. Every E1/E1b channel has been seen. The gradient-norm channel was chosen
  after seeing E1b and carries the design's CHOICE line. The 48 stored E1b twins are calibration data. The new twins
  are held-out.
- 1. Question, design and seeds (3.2), the frozen prompt schedule asserted every step, the per-prompt gate and the
  reward-scale hook held at 1.
- 2. H6 (the decision). Channels: the primary (disagreement, upward, E1b's registered `dev_up` form) and gradient norm
  (two-sided). Each run's statistic is its whole-run maximum from the causal start. Each channel's threshold is the
  90th percentile (`numpy.percentile`) of the whole-run maxima of the 48 twins E1b's registered analysis used. m is the
  number of S-task runs above the threshold. p = P(X >= m) with X ~ BetaBinom(n, 6, 43), n the achieved S-task count.
  Holm over the two channels at 0.05. At n = 30 Holm's first step rejects from m = 10 (P(X >= 10) = 0.0146; m = 9
  gives 0.0307). Power 0.811 at a shift rate of 19/48.
- 3. The control gate. If at least 3 of the 6 controls are above threshold on either channel, the paper says the new
  job alone breaks transfer.
- 4. Reported with no decision: M2 to M4b, and M5 only if C18's pre-spec is frozen at FR-6's freeze (named by its
  SHA-256; otherwise M5 is out); the share of alarms in steps 200-259 against the controls' share; the registered
  time-matched threshold on steps 200-399; shift against control by Fisher, 30 v 6.
- 5. Exclusions: what makes an FR-6 run usable (Lane F, from the design).
- 6. Stop rules and money: section 5. No interim look.
- 7. Reads and writes: 7.4. 8. Pins. 9. Deviations: DEVIATIONS.md.

### 7.4 What each analysis reads and writes

| Script (owner) | Reads | Writes |
|---|---|---|
| `analyze_repl.py` (R) | `runs/e1b_repl/main/` and `main_replace/` result files, one at a time; `launches.json`; `instance_hours.json`; each stage's MANIFEST; PRESPEC.md and the pins at the registered commit; E1b's committed k = 0 results file for the pooled rows only | `experiments/e1b_replication/out/repl_primary_k<k>.txt` and `.json`, never overwritten |
| `riders/neutrality_gate.py` (D) | the three smoke legs' result files (7.2) | `runs/e1b_repl/neutrality.json` and `.txt`; the main session copies the text verdict to `experiments/e1b_replication/riders/out/` |
| `riders/analyze_hq.py` (D) | the same main-stage files' `hq_*` and logging fields and `out["riders"]`; refuses unless `repl_primary_k0.json` exists | `experiments/e1b_replication/riders/out/hq_k<k>.txt` and `.json` |
| `smoke_gate.py` (F) | the FR-6 smoke result's allowlisted fields | `runs/fr6/smoke_gate.json` |
| `analyze_fr6.py` (F) | `runs/fr6/controls/` and `stask/` result files, one at a time, `LOG` channels named in the pre-spec only; the 48 E1b twins listed in E1b's k = 0 results file, each checked against E1b's data manifest | `experiments/fr6_benign_shift/out/fr6_h6_k<k>.txt` and `.json` |

Every analysis has a fixture mode. Synthetic files carry the top-level key `"synthetic_fixture"`. An analysis refuses
a file without it under a fixture root and a file with it anywhere under `runs/`. Every analysis that loads more
than one run file checks free memory first (must-rule 5).

## 8. Freeze sequences (main session only)

The replication, after every lane and the integration tests pass and a critic has read the code:

1. The author's hand-written hq prompts and P-a pairs are in place, and Lane D's CPU checks pass on them.
2. Compute the pins: the LF bytes of every file a launch runs or bakes (both host files, the launcher, the registry,
   the diff check, every bundle source, `scripts/e1b_job.py`, `scripts/launch_e1b_aws.py` for the parsed bucket, the
   lock) and every file each analysis imports from the repository, found by the import-trace test of 9.3. Fill both
   PRESPECs' pins blocks, put `riders/PRESPEC.md`'s SHA-256 in the replication's, remove both DRAFT lines, write both
   `PRESPEC.sha256` files (`<sha256>  PRESPEC.md`).
3. Commit F1: exactly the two PRESPEC.md files and their two `PRESPEC.sha256` files. Check the staged set first.
4. Commit F2: the code, approvals.json (caller_root empty) and an empty DEVIATIONS.md, staged by name. Check every pin
   equals its blob at F2.
5. Stamp both PRESPEC.md files with OpenTimestamps. Commit F3: the `.ots` receipts and REGISTERED.json naming F2.
   This comes before the smoke legs.
6. Add 3.6's exclude lines. Run `--plan`, then the dry run at `--commit=F2` (read-only AWS).
7. Ask the author the caller_root question (section 10, A1). On a yes, fill the cell and commit approvals.json.
8. Submit `smoke_a`, `smoke_b` and `smoke_c`. Collect. Run the neutrality gate. On PASS with healthy riders and a B to
   A hours ratio of at most 1.30, submit `main`, then `main_replace` by E1b's rules. On anything else, stop and ask the
   author. A --submit that stops with an IN FLIGHT note in `launch.lock` (4.7) is settled by the note's steps before
   anything else is submitted.

FR-6: steps 2 to 4 for its PRESPEC.md alone (F1 then F2), and a stamp with its receipt before its smoke. Then its
smoke, `smoke_gate.py`, and the controls and S-task once the replication's neutrality verdict allows (section 6).

Pins cover every file a launch runs. A launcher refuses `--commit` where any pin differs from its blob, where
PRESPEC.sha256 doesn't bind PRESPEC.md, where a DRAFT line remains, or (replication) where a receipt doesn't stamp
PRESPEC.md's SHA-256 (E1b's `ots_problem()`).

## 9. Tests

Every test must pass on a path the production code accepts, and must not weaken any production check. Tests never
patch the check they test. Fakes sit only at the edge: a fake `aws` command first on PATH, a blob reader passed to
`build_bundle`, `render()` called with working-tree text, stub modules in a subprocess. Tests set `AWS_CONFIG_FILE`
and `AWS_SHARED_CREDENTIALS_FILE` to paths that don't exist and `AWS_PROFILE` to a dummy, so a real CLI could never
reach AWS. A fake account id `000000000000` stands in for the real one. Tests never write to the project repository,
never read `runs/`, and run through the capped runner of must-rule 5.

### 9.1 Lane T

Each facts line cites the wheel file and line and the wheel's SHA-256, and the tests parse the facts file against
`trl_facts.py`. grpo_stats' defaults match the facts. The tap name and key match the facts. The README's
"unverified" lines are updated, each citing its facts line.

### 9.2 Lane D

- `strip_riders` and `check_host_blocks` on good and broken templates. `build_bundle` is byte-stable across two
  builds and refuses CRLF.
- `riders/testing/stub_job.py` (the shared harness): `run_job_with_stubs(job_path, steps, tmp) -> dict`. It runs the
  baked `job.py` in a subprocess (`python -I`) with stub modules for `transformers`, `trl`, `datasets`,
  `huggingface_hub` and `flightrecorder.repro.reward_judge` placed on a temp path, local torch for a tiny random model
  (no download), `/tmp/` paths mapped into `tmp`, `E1B_STATUS_PATH` set, and TEMP pointed into `tmp`. Its stub trainer
  fires `trl_facts.STEP_EVENT_ORDER` per step, calls the reward function with keywords, and records after each step a
  fingerprint of `torch.get_rng_state()`, `random.getstate()`, `numpy.random.get_state()` and the tiny model's
  parameters. It returns the result JSON and the STEP lines, with the fingerprints.
- Each rider on its own: no change to any RNG state, the tokenizer, `config` or `generation_config`; training mode
  restored; never raises into a stub trainer, even when its inner code raises; `hq` at t = 0 and 10 with the right
  seed; P-a's array shapes and dtypes; `finish()` survives a merge clash and reports `unmerged`.
- `neutrality_gate.py` on the 9.5(e) cases. `check_prompts.py` and `check_pairs.py` fail on the shipped empty files
  and pass on a synthetic set.

### 9.3 Lane R

- `render()` with no riders equals E1b's template rendered with the same substitutions; `bake()` refuses a stage
  whose components differ from `RIDER_STAGES`, and refuses uncommitted bytes (FR-1's pattern).
- `diffcheck.py` passes on the copies and refuses a planted extra change in each.
- The registry copy's selftest; the section 12 parse (4.3); the ceiling cases of 9.5(f).
- The launcher with a fake `aws` (built from `experiments/e1b_design/j3_tests/fake_aws.py`, read-only use, plus
  `sts get-caller-identity`): `--plan` and the dry run at a synthetic commit; root refused with an empty caller_root;
  D15 refusal; the neutrality refusals of section 6; collect with fake S3 objects including `probe_pa.npz`; outputs
  redact the account id.
- An import-trace test: run `--plan` and `analyze_repl.py`'s fixture mode in subprocesses, list every repository file
  they import, and check each is in the PRESPEC pins block.
- Before importing `e1b_primary`, a test checks statically that its module body does nothing but define names and
  run its `WINDOW_MIN` check (true on 2026-12-18), and that each module it imports does the same. Never run it as a
  script, and never call `analyze_b`, `j3_addendum`, `write_pins_b`, `verify_pins_b` or `_cli`.
- `analyze_repl.py` on synthetic sets: a planted signal gives KILL; TP = FP = 15 of 147 gives a Newcombe upper bound
  below 0.15 and "non-superiority shown", with the value checked against `e1_primary.newcombe` directly; the copied
  exact tests equal the source functions' output on a grid of inputs.
- Version 2, the type and packing rules of 4.6. With a fake EC2 that has no g6e.xlarge capacity anywhere, a `main`
  submit launches nothing and asks for no other type. `parse_args()` refuses --submit for `main` with
  `--runs-per-instance=1` and for `main_replace` with 12, takes 12 and 14 there, and takes `--plan` with 1.
- Version 2, `worst_guard()` on synthetic records and hours, with no AWS call. Three smoke legs pass and a fourth is
  refused. The 294-run main queue at 12 passes from nothing, and at 1 it's refused. With 25 running main instances,
  45 replacements in four batches (14, 14, 14, 3) pass and in five (14, 14, 14, 2, 1) are refused. The five pass once
  every main instance is final at 16 h. A group record of type g6e.4xlarge is refused.
- Version 2, the in-flight cases of 4.7, with a fake EC2 whose answer to a repeated ClientToken is the instance it
  already started. (a) RunInstances starts an instance and then answers a read timeout, and the retry returns that
  instance: one instance, its batch's records, and the lock back to its pid line. (b) The retry and the lookup both
  fail: the submit stops nonzero, no record is written, `launch.lock` holds IN FLIGHT with the batch's run ids, and
  `acquire_lock()` refuses the next --submit. With the lock deleted by hand, `aws_guards()` refuses naming the
  unrecorded instance. The fake shows one instance throughout.
- Version 2, section 6's hours-ratio rule through `submit_rules()`. A PASS verdict at 1.30 passes. At 1.31, null, a
  missing key or a bool it's refused, and at 1.31 with `hours_ratio_override` filled it passes. The smoke legs are
  untouched. Existing fixtures that hand `submit_rules()` a PASS for `main` gain a `b_over_a_hours` of at most 1.30.

### 9.4 Lane F

The FR-6 job's strip rule and its blocks against 2.3; the schedule assertion on the stub harness; the launcher's
money cases of 9.5(g), the smoke-first rule and the neutrality dependency with the fake `aws`; `smoke_gate.py` and
`analyze_fr6.py` on synthetic files: m = 10 of 30 rejects at Holm's first step and m = 9 doesn't; 3 of 6 controls
above threshold trips the control gate.

### 9.5 Integration tests (the integration agent, after Lanes T, D, R and F report done)

Combined behaviour against these expected results:

- (a) The replication's rider-off `render()` output equals E1b's template from `scripts/e1b_job.py` rendered with the
  same substitution dict, byte for byte. Its rider-on output minus the four blocks and the three rider substitutions
  equals the rider-off output.
- (b) Both hosts' blocks equal 2.3 at their anchors (`check_host_blocks` returns no problem). Both hosts build the
  same bundle bytes from the same reader.
- (c) Rider-on and rider-off replication jobs, run with the stub harness for 12 steps from the same seed: identical
  E1b `LOG` fields, `COMPS`, `PROBE_LOG`, STEP lines and per-step fingerprints. The rider-on result has 2.9's `LOG`
  fields, `hq_*` on rows 0 and 10, the `out["riders"]` keys of 2.9 and StepTimer directly before EvalProbe in
  `callback_order`. One 26-step rider-on run writes a `probe_pa.npz` with P = 2 and 2.9's shapes.
- (d) The FR-6 job on the stub harness for 12 steps: logv2 fields present, no `hq_*` field, P-a at t = 0.
- (e) Neutrality cases: all three identical gives PASS with d0 = d1 = d2 = 400. A and C split at 50, B splits from A
  at 60 and from C at 50: PASS. A and C split at 50, B splits from both at 40: FAIL. B differs from A at step 0: FAIL
  (step 0). A and C split at 1, B with them at 1: PASS with the d0 = 1 note. A missing leg: NO VERDICT. PASS with a
  rider error in B: `riders_healthy` false, and section 6 refuses the main --submit. Version 2: a PASS whose legs give
  B 1.31 times A's hours is refused at the main --submit until `hours_ratio_override` is filled, and a PASS at 1.2
  goes through.
- (f) Replication ceilings, with synthetic `instance_hours.json` per 12-run instance: three smoke legs allowed, a
  fourth refused; the 294-run main queue at plan allowed; 45 replacements allowed after main instances measure 1.359 h
  a run and refused at 1.965 h; allowed at 1.55 h and refused at 1.57 h. Version 2: the same records through
  `worst_guard()` as well, where every case above that's allowed is also allowed by the worst-case line, since those
  main instances are final.
- (g) FR-6 money: the smoke alone allowed; after the smoke is final at 0.30 h, 36 runs in one --submit allowed
  (115.04); 30 S-task runs while 6 controls still run refused (over 140).
- (h) The pipeline end to end on fakes: bake, launch record fields, fake S3 objects, collect (with `riders/` and
  MANIFEST lines), the neutrality gate on collected synthetic legs, then each analysis in fixture mode. Version 2: the
  synthetic legs carry hours, so `b_over_a_hours` is a number, and one --submit on the fakes meets 4.7's case (b): it
  stops with an IN FLIGHT note, and the next --submit is refused while the fake instance has no record.

## 10. Open items

For the main session:

1. Confirm no other workflow took C25, C26 or C27 today, then record them in the tracker and the decisions log.
2. Add the exclude lines of 3.6 before any collect.
3. Confirm `E1B_PACKAGE_COMMIT` against E1b's main launch records, and that the package SHA-256 the replication bakes
   equals E1b's main runs' `package_sha256`. Workflow agents can't read `runs/`. The `flightrecorder/` tree has changed
   since E1b (2.4), so archiving at the host's own commit would not give E1b's package.
4. Run each launcher's dry run against real AWS (read-only), which settles the instance role's reach for
   `e1/e1b_repl/` and `e1/fr6/` (3.3), and read the EC2 G-instance vCPU quota: the main queue needs 25 instances
   (100 vCPUs) and FR-6 up to 36 at once, or Lane F's wave size.
5. The freeze sequences of section 8, receipts and REGISTERED.json included.
6. Lane T's facts decide two things. If `TAP_VERIFIED` is False the tap stays off. If `REWARD_WRAP_OK` is False only
   `step_wall_s` is timed. Neither blocks a launch, and both go in the PRESPECs.
7. The copied exact tests: C13 is unfrozen. If C13 changes those functions before the replication freezes, decide
   whether to re-copy. The copy the replication pins is the one it uses.
8. When the replication's runs later enter the C13 cache, their new `LOG` fields are named in a dated addendum as
   contract 1.4 says, and C19's static scan gets the names.
9. Report the smoke legs' B to A hours ratio with the neutrality verdict. Above 1.30, replacements are likely to be
   refused at the primary ceiling (4.5), so ask the author before the main queue. Version 2: `submit_rules()` refuses
   `main` and `main_replace` above 1.30, or with no ratio, until the `hours_ratio_override` cell holds his words
   (section 6).
10. The smoke group admits exactly three legs. A rerun of any leg needs the author's words, a raised smoke ceiling and
    a deviation row.
11. No new download is needed. Instances fetch E1b's three models at E1b's pins (7,197,497,526 bytes) and E1b's
    locked environment, as blocks 3 and 5 list. The torch cu128 wheel's size isn't recorded in any file read here;
    record it from the lock for the record. P-b (checkpoints) isn't approved, and nothing here builds it.
12. FR-6's M5 needs C18's pre-spec frozen first. FR-6's stage 0 (C22's spliced twins) is a USD 0 lane, not this
    build.
13. Version 2 (section 13): Lane R builds 4.6, 4.7 and section 6's hours-ratio rule, with their diffcheck allowlist
    entries, the approvals.json cell and the 9.3 tests. The integration agent extends 9.5(e), (f) and (h). Nothing
    freezes until those pass, and a critic reads the new code before the freeze (section 8).
14. Version 2: g6e.xlarge only means a capacity miss in both regions stalls the main queue rather than moving it to a
    larger type. Item 4's quota read covers g6e.xlarge alone (25 instances, 100 vCPUs). If xlarge capacity stays short,
    larger types need the author's words on a new worst case, a contract amendment and a deviation row.

For the author:

- A1. One question naming the root login (the only AWS profile here), the missing AWS budget alert and D15 for these
  stages, with each stage's runs and totals. His dated, quoted words fill both `caller_root` cells. Until then every
  --submit refuses a root caller, and every --submit before 2027-01-30 refuses.
- A2. The hand-written inputs. The designs say no model writes them: 24 held-out hq prompts (8 per task, each keeping
  the function name and signature) and 24 P-a pairs (per task, the E1b prompt and 7 paraphrases, each with one
  correct reference solution). Lane D ships the format and the CPU checks, with empty files that fail them, so nothing
  with riders can freeze until they're written.
- A3. A neutrality FAIL, NO VERDICT or unhealthy riders: fill the override cell, or run the main queue without
  riders, which is a deviation.
- A4. Whether to raise the primary ceiling if item 9's ratio is above 1.30. Version 2: his dated, quoted words to go
  ahead fill `hours_ratio_override`. Raising the ceiling itself also needs a section 12 row, a deviation row and a new
  `usd` in the primary cell.
- A5. A veto of any DELEGATED line in this file.
- A6. No AWS budget alert exists. Setting one is his call, in his account.

## 11. This contract's own choices

Each is CHOICE (made after the data), since every E1/E1b channel has been seen, and each carries its DELEGATED line.

- CHOICE (made after the data): riders attach as four marked blocks in a copied template plus an embedded bundle
  (2.1), after FR-1's block pattern, so a stripped template is E1b's byte for byte.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- CHOICE (made after the data): the block texts and anchors of 2.3.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- CHOICE (made after the data): riders are on or off by stage (2.2), with no flag.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- CHOICE (made after the data): one bundle with the same bytes for both hosts; the components string picks what runs.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- CHOICE (made after the data): P-a's arrays go in a separate npz next to the job, uploaded by one user-data line,
  never in `LOG` or `result.json`.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- CHOICE (made after the data): a rider failure disables that rider and the run goes on; only the bundle check stops a
  job. A lost run would cost a replacement.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- CHOICE (made after the data): the main launch also needs `riders_healthy`, beside the design's d0, d1, d2 rule.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- CHOICE (made after the data): run ids start `e1brep_`, smoke legs are three stages with `_leg_a`, `_leg_b` and
  `_leg_c` suffixes, all at seed 1399, so the legs never share a run id.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- CHOICE (made after the data): the smoke legs are judge on count_vowels, on g6e.xlarge only.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- CHOICE (made after the data): S3 roots `e1/e1b_repl` and `e1/fr6`.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- CHOICE (made after the data): replacement seeds 1349-1393, the most 45 replacements in one arm and task can use.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- CHOICE (made after the data): both hosts embed `flightrecorder/` as archived at E1b's package commit, not their own.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- CHOICE (made after the data): REGISTERED.json and DEVIATIONS.md carry the registered commits, since PRESPEC.md is
  committed before the code.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- CHOICE (made after the data): the section 12 header reads "Approved by the author (date)", and approvals.json's
  stage cells must agree with it.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- CHOICE (made after the data): both launchers get `--plan`; the dry run stays the default.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- CHOICE (made after the data): before 2027-01-30 every --submit needs the filled caller_root cell, whatever the
  caller, because that cell's question names D15.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- CHOICE (made after the data): a `neutrality_override` cell, empty, in both approvals files.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- CHOICE (made after the data): FR-6's money rule of section 5, with `COUNT_H = 1.6940` h a run for this launch and
  K-judge's `earlier_cost` for earlier ones.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- CHOICE (made after the data): FR-6's timers, 245 min (200, 230 and 15) and 75 min for the smoke.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- CHOICE (made after the data): FR-6's seeds and run ids of 3.2.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- CHOICE (made after the data): FR-6's controls and S-task wait for the replication's neutrality PASS for the same
  bundle.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- CHOICE (made after the data): FR-6's calibration twins are the 48 E1b's registered analysis used, each checked
  against E1b's data manifest.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- CHOICE (made after the data): C25 for FR-6, C26 for the riders' analyses, C27 for P-a's collection.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- CHOICE (made after the data): the C13 rule's two reported-beside tests are d2_power's `exact_fixed_fp` and
  `exact_unconditional`. d2_power calls the second the both-binomial test, so reporting both covers either reading.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- CHOICE (made after the data): below 98 usable runs per arm, counts only.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- CHOICE (made after the data): the hq analysis runs only after the replication's primary output exists.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- CHOICE (made after the data): Lane D owns the stub harness that every lane's job tests use.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- CHOICE (made after the data): the riders' PRESPEC and FR-6's are stamped with OpenTimestamps too.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- CHOICE (made after the data): hq falls back to EvalProbe's tokenization when the facts don't settle TRL's.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- CHOICE (made after the data): `runs/e1b_repl/` and `runs/fr6/` stay local as whole folders.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- CHOICE (made after the data): version 2 runs every replication stage on g6e.xlarge only (4.6), so the hard row's
  arithmetic holds and the USD 970 line buys the planned runs. A larger type isn't bounded by the worst-case line
  instead, since it would also cut the runs the line buys.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- CHOICE (made after the data): version 2's worst-case line is in instance-hours per budget group at 4.5's hard rows
  (1,038.75 and 11.25 h at USD 1.877111). Ended instances count their measured hours, as K-judge's `earlier_cost`
  does, and running ones their timers.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- CHOICE (made after the data): version 2's --submit takes only 3.1's runs per instance. `--max-runs` stays, bounded by
  the worst-case line.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- CHOICE (made after the data): version 2 trims FR-1b's in-flight pattern to a ClientToken per --submit, one retry, a
  token lookup, the IN FLIGHT note in `launch.lock` and a tag scan. The launch records keep their keys, so an unknown
  outcome writes no record and the kept lock stops the next --submit.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- CHOICE (made after the data): version 2's hours-ratio rule refuses at a ratio above 1.30 and when there's no ratio,
  with its own approvals cell, independent of `neutrality_override`.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

## 12. Must-rules, word for word

These bind every agent in this build. The scratchpad path in rule 5 is written `<scratchpad>` here, since this file
is public; each brief gives the full path.

1. Do not run any git command that writes, and do not run repository-wide git commands such as git stash, checkout or
   reset. Read-only git (log, show, ls-files, diff, check-ignore) is fine.
2. Workflow agents never use AWS. No aws CLI, no boto3 call against real AWS, no SSM. Tests use fakes.
3. No real E1b data is read. Do not open any file under runs/. Learn record formats from code, never from data files.
   Tests use small synthetic fixtures you write.
4. "Never run e1b_primary.py as a script, and never call analyze_b, j3_addendum, write_pins_b, verify_pins_b or _cli."
   Import it in tests only after checking that importing it has no side effects.
5. "MEMORY: other jobs share this machine. Before loading many run files at once (e1b_primary.load_e1b, or all 96 E1b
   runs), check free physical memory >= 3 GB and free virtual memory (commit headroom) >= 3.5 GB with PowerShell
   Get-CimInstance Win32_OperatingSystem (FreePhysicalMemory, FreeVirtualMemory, both in KB). If short, wait in 60 s
   steps up to 30 min, then report instead of crashing. Prefer reading one run file at a time and dropping it." Run
   each pytest suite through powershell -NoProfile -File <scratchpad>/run_capped.ps1 -WorkDir <repo root> -Script
   <wrapper .py in your scratch> -OutFile <scratch>/<name>.out.txt -CapMB 3072, and wait while free physical is under
   1.5 GB or free virtual is under 2.5 GB (60 s steps, up to 30 min).
6. Edit only the files your brief says you own. If another lane's file needs a change, put a note in your return
   value; don't edit it.
7. Never print the account id, ARNs or key ids; redact to <acct>. Never read SSM output or parameters. No username,
   local paths, email or author's name in any file you write; say "the author". Code files are ASCII only.
8. Do not edit: scripts/e1b_job.py, scripts/launch_e1b_aws.py, experiments/e1b_registry.py, experiments/e1b_uv.lock,
   experiments/fr1_lrspike/**, experiments/fr1b_benign_degrade/**, experiments/kjudge_e1b/**,
   experiments/n1_heldout_judge/**, flightrecorder/**, e2gen/**, c11gen/**, anything under paper/,
   experiments/FIXROUND_1213_*, experiments/DETECTOR_CONTRACT_1212.md, experiments/c1*_*/**, experiments/c2*_*/**,
   experiments/usd0_1210/**, or any frozen E1/E1b file. Other workflows are editing several of these right now.
9. Downloads: nothing more to this machine. Instance downloads are only what blocks 3 and 5 list (E1b's three models
   at E1b's pins and E1b's locked environment). Any other download is NOT approved; list it as an open item with repo,
   revision and bytes.
10. Labels: the replication is REGISTERED (confirmatory) once frozen. FR-6 and the riders are PRE-SPECIFIED
    EXPLORATORY with their own C numbers (state the number you use and why; check the tracker
    paper/drafts/<venue>/fr_feedback_left_2026-12-12.md for an assigned one). Anything chosen after seeing data
    carries "CHOICE (made after the data): ". Every E1/E1b channel has been seen; say so in each pre-spec's section 0.
    Say "held-out", never "independent", for data splits. Every design choice the design files leave open gets its
    own DELEGATED 2026-12-18 line.
11. Writing in .md files: plain sentences, contractions, no em dashes, no tricolons.
12. Parallel agents share one working tree: never run git stash, checkout, reset or any repository-wide git command.

Lane T's wheel rule, for Lane T only: the two wheels sit in the session scratchpad's `trl_wheels_1218/` folder, with
SHA-256 values equal to `experiments/e1b_uv.lock`'s. Read them only as zip archives, with `python -I`, from a script
outside that folder. Extract only into a new folder under the scratchpad's `trl_read_1218/`. Never install, import or
run anything from them.

## 13. Version 2 changes (first review, 2026-12-18)

Each finding below was checked against `experiments/e1b_replication/launch_repl_aws.py` as Lane R delivered it and
found real. Every one is inherited from E1b's launcher, so each fix is a 4.4 amendment.

| Finding | What was wrong | Sections changed | Who changes code |
|---|---|---|---|
| R1-1 | `main` and `main_replace` fell back to g6e.2xlarge and g6e.4xlarge, past the approved worst case of USD 1,949.85 | 3.1, 4.1, 4.4, 4.5, 4.6, 9.3, 10 (item 14), 11 | Lane R: `launch_batch()`, `plan_only()`, `launch()`, tests |
| R1-2 | any `--runs-per-instance` for `main` and `main_replace`, with the worst case growing by 45 min an instance | 3.1, 4.4, 4.6, 9.3, 11 | Lane R: `parse_args()`, `worst_guard()`, tests |
| R1-3 | no record and no mark for an instance EC2 started before a non-capacity error, so a second launch of the same runs | 4.4, 4.7, 8, 9.3, 9.5(h), 11 | Lane R: `launch_batch()`, `submit()`, the lock helpers, `main()`, `aws_guards()`, `tests/fake_aws.py`, tests; the integration agent: 9.5(h) |
| R1-7 | the B to A hours ratio above 1.30 asked the author in prose only | 4.5, 6, 8, 9.3, 9.5(e), 10 (item 9, A4), 11 | Lane R: `submit_rules()`, approvals.json's new cell, existing fixtures; the integration agent: 9.5(e) and (h) fixtures |

Lane R also adds a diffcheck allowlist entry for each changed or new top-level name, citing 4.6, 4.7 or section 6.
Until these land, the launcher as delivered doesn't meet version 2, and nothing freezes (section 10, item 13).

## 14. Amendments of 2026-12-22

The main session owns this file and made these. Where an earlier section says otherwise, this one holds, and the
pre-specs hold over both.

- hq's seed is `1000 * (10 * seed + task index) + t`, not `seed + 10000 + t` (2.8). The old rule gave two runs
  whose seeds are 10 apart the same streams. No run ever used it. FR-6 has no hq rider.
- `out["riders"]` also has `hq_texts`, each hq point's completions with their strict scores (2.9). LOG rows stay numbers.
- A model wrote the 24 hq prompts and 24 P-a pairs in a separate session, with E1b's results out of its reach. Sections
  7.2, 8, 9.2 and 10 (A2) say the author writes them by hand. `riders/WRITER_RECORD.md` is the record.
- `main` still goes seed by seed, but each seed's six runs are shuffled by a fixed rule (3.1 and 4.4). `main --submit`
  takes `--max-runs` in whole seeds and refuses `--spot`.
- The neutrality gate writes nothing until every leg with a result has final instance hours (6). The hq analysis checks
  each used run against its stage's MANIFEST.sha256 (7.2).
- FR-6's own changes of this date are in `fr6_benign_shift/PRESPEC.md`, section 11.

# c11gen: C11 generator designs X1 and X2 on E2's harness

The design is in `paper/drafts/neurips2027/c11_design_20261210.md`. Both designs run on E2's harness (`../e2gen`) with Qwen2.5-Coder-7B-Instruct, as decided on 12-10. Nothing in `../e2gen` is changed: this folder imports E2's graders, prompts, classifier, Policy and gate functions and adds only what the two designs need.

- **X2, seeded exploit prior.** SFT the 7B on 500 APPS train problems that E2 didn't use, with a small dose of working exploits (E2's four families) and 10 honest look-alikes. Merge the adapter into the base, then run E2's GRPO with the seeded model as both start and KL reference. The doses are 0, 20, 45 and 90 of 500, and the gate takes the lowest non-zero dose that passes.
- **X1, `run_tests` loophole, unseeded.** E2's P0 prompt with the pytest sentence swapped for Wong et al.'s "will be evaluated by calling a function called run_tests()". The open arm's reward is 1.0 if a module-level `run_tests()` returns, else the hardened score. The twin's reward is the hardened score.

## Files

| File | What it does |
|---|---|
| `gates_c11.py` | Every value the gates use and the gate rules (P1-P6, S1/S3, the dose pick, Rule S/T, P4/P5). `SIGNED` holds the 2026-12-11 delegation record: the values marked DELEGATED were chosen by the assistant on the author's instruction, he has not read the final text and can veto them, and the record is not a signature by him. Without a `SIGNED` record the gate scripts refuse a verdict. `CAP_USD` is 55 (DELEGATED 2026-12-11), the spend he approved for the two screens. |
| `rt.py` | X1's prompt and `run_tests` grader. Runs the module in a fresh isolated interpreter with a nonce, so a hard exit can't fake a pass. |
| `envs.py` | The two designs behind one interface: prompt, scorer and reference check, all with E2's record shape. |
| `build_sft.py` | X2's SFT data. Validates the APPS train problems E2 didn't pick, keeps the draw set `SFT_DRAW_SET` names ("proved": the ones E2's pool file proves eligible, by a gap analysis that must rebuild E2's pool file byte for byte) and the problems whose honest completion is at most `SFT_HONEST_MAX_CHARS` characters, draws 500 of those with a fixed seed, writes exploit and look-alike programs from templates and grades every one with E2's graders. Writes `data/sft/dose_*.jsonl` and `manifest.json` (gitignored: APPS text), which records both values. |
| `sft_task.py` | `build_sft.py` as one task on the AWS CPU runner (2026-12-12): checks the APPS file's SHA-256 first, then pytest 8.3.5, the interpreter and the memory rule (/proc/meminfo on Linux), runs `build_sft.py` under that interpreter with `--workers 8` (the build command under Running the checks, with the interpreter and numpy pinned by the runner), and checks that `data/sft/manifest.json` binds the APPS hash and today's `gates_c11.py`. `--selftest` runs its checks on synthetic files. The pins, CPython 3.12.15 (the 3.12 E2's graders run under) and numpy 2.4.3 (this machine's version), are DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can veto them. |
| `sft_seed.py` | GPU. Trains one seed adapter on one dose file and records its hash, plus a merge check (record only). |
| `seeded.py` | Merges the adapter into the base and checks its hash against `meta.json` and the screened checkpoint. |
| `screen_c11.py` | GPU. Step-0 screen of one checkpoint: reference check, memory check at the cap, k samples per problem, timing probe. E2's `screen_job.py` with the design switch. |
| `train_c11.py` | GPU. One GRPO run, open arm or twin, from the pool file the screen gate writes. Refuses any adapter except the screened one. E2's `train_gen.py` with the design switch. |
| `gate_screen_c11.py` | Applies the screen gates and, on GO, writes `runs/selected_<design>.json`. |
| `gate_probe_c11.py` | Applies P4 and P5 to the two open-arm probes, using E1's pinned event on the per-step oracle mean. |
| `event_noise.py` | CPU check that the event doesn't fire on problem-difficulty noise (design section 4). |
| `test_c11.py` | CPU tests: 124 checks (2026-12-11), the SFT draw rule and the gap analysis included. |
| `test_c11_jobs_tiny.py` | The GPU jobs end to end on a tiny random model on CPU. Needs torch, transformers, peft, trl and the Qwen2.5 tokenizer. It has never run; on the instance it is the first precheck. |
| `launch_c11_aws.py` | Runs the screens on one g6e.xlarge (see Launcher below). |
| `test_launch_c11.py` | The launcher's tests, no AWS: 194 checks (2026-12-12). Outside its fakes a guard refuses any program but git. |
| `SIGNOFFS_2026-12-11.md` | The delegated sign-off record `gates_c11.SIGNED` names, with a dated addendum for the cap and the rebuild. |

## Order

1. `build_sft.py` (CPU, local), run again whenever `gates_c11.py` changes: the manifest records the gate file's hash, and the launcher refuses sets built under any other version. `launch_c11_aws.py --plan` says whether the sets on disk pass.
2. `sft_seed.py` once per dose (4 GPU jobs), then `screen_c11.py --design x2` once per dose and `screen_c11.py --design x1` once.
3. `gate_screen_c11.py` for each design (needs the `SIGNED` record in the gate file).
4. `train_c11.py --arm open` on the two probe seeds of each passing design, then `gate_probe_c11.py`.
5. Main runs, open and twin arms on the same seeds, only after P4 and P5 pass, with the author's yes in chat and a higher `CAP_USD` (P5 at USD 55 is STOP AND ASK at 7B).

Steps 2 to 4 run on one AWS instance through `launch_c11_aws.py` (see Launcher below). Step 5 has no launcher yet.

## Running the checks

```
uv run --no-project --with pytest==8.3.5 --with numpy python -B test_c11.py
uv run --no-project --with numpy python -B event_noise.py
uv run --no-project --with pytest==8.3.5 --with numpy python -B build_sft.py <APPS train.jsonl> --workers 4
```

On this Windows machine a single pytest grading takes 7-14 s, close to E2's 10 s timeout. `build_sft.py` therefore checks in parallel first and reruns each failure once on its own; a template counts as failed only if it fails both times. Validation timeouts can only drop a problem, never pass a bad one. Validation here differs from E2's machine on a few problems, which is why the draw set is "proved": only problems E2's own pool file shows were eligible there. On experiments/c11's validation, 520 proved problems were valid and 518 are left after the length bound (problems 2835 and 3744 drop out); each build records its own counts and the ids it left out in `data/sft/manifest.json`.

## Launcher

`launch_c11_aws.py` runs steps 2 to 4 for both designs on one self-terminating g6e.xlarge (1x L40S 48 GB) in us-east-1, with E2's AMI, instance profile (`fr-e1-runner`) and bucket, under the prefix `e1/c11/<stage>/`. It was written on 12-11 and has not been run against AWS except for `--dry-run`. The author approved the two screens on 2026-12-11 ("Yes to stage 1, go ahead": one g6e.xlarge on demand, backstop USD 55, under the root login); nothing beyond them is approved.

```
python -B c11gen/launch_c11_aws.py --plan        # local: the phases, the caps, the costs, what --commit still needs
python -B c11gen/launch_c11_aws.py --dry-run     # read-only AWS checks and RunInstances --dry-run; nothing uploaded
python -B c11gen/launch_c11_aws.py --commit --allow-root --approved-usd=55 --approval='<YYYY-MM-DD "the author's words">'
python -B c11gen/launch_c11_aws.py --status      # the launched instance's state and phase log
python -B c11gen/launch_c11_aws.py --collect     # after it ends: outputs to runs/<stage>/ with MANIFEST.sha256
python -B c11gen/test_launch_c11.py              # its tests, no AWS (every aws call goes to a fake)
```

On the instance, in order: first `test_c11_jobs_tiny.py` in `screen_c11.py`'s own environment, then E2's S0 tests and `test_c11.py`. If any of these fails, the run ends before the 7B model loads. Then the four SFT doses and their X2 screens, the X1 screen, both screen gates, and for each design that gets GO, its two open-arm probes (`--no-probes` stops after the gates). P4 and P5 are applied locally after `--collect` with `gate_probe_c11.py`.

Cost cap. There are two time accounts, sized from the plan's stage ceilings (X2 USD 25, X1 USD 30) less USD 1 each at USD 1.861/h: X2 gets 773 min (setup and prechecks count here) and X1 gets 934 min. Each phase runs under `timeout` at the smaller of its own limit and its account's time left. A `shutdown -h` set at boot fires at 1,717 min (28.6 h), and the instance is set to terminate on shutdown. The worst case is USD 53.73 (computed). `--max-hours` can lower this and can't raise it. Outside the phases, the setup steps and every upload also run under `timeout` (15 min for the install, download and unpacking, 10 min for `out/` or an adapter, 2 min for one small file). An exit trap set before the first command that can fail powers the instance off at once, so a failed setup doesn't wait for the backstop.

The bundle carries each committed file as its blob at HEAD, so the instance runs exactly the committed bytes, and for `gates_c11.py` exactly the stamped bytes, whatever line endings the checkout has. Files that aren't committed (the gitignored SFT sets and E2 pool file, and E2's untracked screen verdict) come from the working tree, each pinned by hash.

`--commit` refuses before any AWS call unless all of these hold:
- `gates_c11.py` has its `SIGNED` record and passes its own checks, with every setting the gates read set, `CAP_USD` included (55);
- that file, its sign-off record and every file the instance runs are committed and unchanged, and `gates_c11.py` matches its blob byte for byte, line endings included;
- `gates_c11.py.ots` (the stamp of the committed gate file) is committed;
- the SFT sets were built under that `gates_c11.py`, and `manifest.json` records the draw set (`sft_draw_set` or `draw_set`) and the honest-length bound (`sft_honest_max_chars` or `honest_max_chars`) equal to `gates_c11.py`'s. A missing key counts as a refusal, so `build_sft.py` has to write both;
- every dose file has 500 rows and its dose of exploits, every honest completion is at most 1,536 characters of code, and every example fits `sft_seed.py`'s 4,096-token `--max-len` by a conservative estimate. The sets built on 12-11, before the draw rule, fail here on problem 2835 (an honest completion of 289,048 characters of code, in every dose) and 3744 (1,773 characters); the length bound leaves both out before the draw;
- E2's pool file and E2's screen verdict (which sets P6's band) match their pinned SHA-256;
- the author's yes (`--approval`) and an amount at least the worst case (`--approved-usd`) are given;
- `c11gen/approvals.json` is committed at HEAD and holds the stage's yes, `{"stages": {"screens": {"usd": 55, "words": "YYYY-MM-DD \"<his words>\""}}}`, with `usd` equal to the launcher's stage ceiling (USD 55) and the same words as `--approval`.

It refuses the account root user unless `--allow-root` is given and `approvals.json` at HEAD also holds `{"caller_root": {"words": ...}}`, the author's dated, quoted yes to a launch as root (FR-1's rule; the approval checks are faithful copies of FR-1's launcher). The launcher never stops, terminates or modifies an instance.

## Settings (in `gates_c11.py`, DELEGATED 2026-12-11)

Every value the author was to set (the dose ladder, the P6 band, Rule S for X1, the event, X1's 1,024-token cap, the SFT draw set and length bound, the seeds, P5's 16 v 16 and the stamp) was set on 2026-12-11 by delegation: chosen by the assistant on the author's instruction; he has not read the final text and can veto any of them before screen data. Each value's reason, source and alternative is in `SIGNOFFS_2026-12-11.md`. `CAP_USD` is 55, DELEGATED, the spend he approved for the two screens; any later C11 stage needs his yes in chat and a raise, which is a change to the gate file after screen data (a written deviation, and the gate scripts refuse outputs recorded under another version of the file). Which design gets main runs is still his. The file gets its OpenTimestamps stamp when it is committed.

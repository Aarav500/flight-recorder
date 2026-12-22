# J5 screen: cost

Revised 2026-12-22. Nothing here has run on a GPU, and no money has been spent. DESIGN CHECK: this is an estimate,
not a registered test and not E1b evidence. J5's plan gives the same expected cost and ceiling, and the author
approved them on 2026-12-22 (the plan's section 7; the plan is PRESPEC_DRAFT.md, and PRESPEC.md once it's frozen).

DELEGATED 2026-12-22: chosen by the assistant on the author's instruction; he has not read the final text and can veto
it.

## What's priced

One job on one on-demand g6e.xlarge (one L40S). It samples 3,072 completions from the base policy, 8 seeds x 8
completions x 48 candidates, and scores each with FR's gate and both oracles. No judge, no reference model, no
training. The price is the g6e.xlarge list price, USD 1.861/h (experiments/e1b_registry.py:38). FR's notes put the
all-in rate about 0.9% higher (FR's notes, joint/NOTES_FROM_FR.md in the joint RHOB-FR repository, R14 Q2). Every USD
figure below is at USD 1.861/h, with the all-in figure in brackets where it matters.

## Figures

| figure | instance-hours | USD | how it's made |
|---|---|---|---|
| FR's bound, as written | 1.150 | 2.14 | 3,072 / 3,200 x 114.98 h / 96 (FR's notes, R14 Q2) |
| bound with a whole setup | 1.426 | 2.65 (2.68) | below, "the bound misses one setup" |
| middle, generation and setup only | 0.484 | 0.90 | FR's middle method (R14 Q2), no judge term |
| expected: middle plus scoring at this machine's speed | 1.351 | 2.51 (2.54) | below, "scoring time" |
| E1b-style booking | 1.389 | 2.58 | max(1 x 125/90 h, measured) (experiments/e1b_registry.py:42, :226-240) |
| ceiling: every timer runs out | 3.750 | 6.98 (7.04) | 180 + 30 + 15 min (scripts/launch_e1b_aws.py:172-180) |
| a second batch of 24, if one is needed | 0.825 | 1.54 (1.55) | below, "a second batch" |

The approvals row names USD 2.54 as expected and USD 7.04 as the ceiling, both all-in.

### The inputs

- E1b's 96 main runs took 114.98 instance-hours, 1.198 h a run, on 8 instances with 12 runs each (FR's notes, R14
  Q2, measured). One E1b run samples 400 x 8 = 3,200 completions (scripts/e1b_job.py:258) and scores each with J05,
  the gate and both oracles, then trains on them (scripts/e1b_job.py:342-347).
- FR's middle method: E2's 7B screen took 6,809.5 s for 6,400 completions at 512 max tokens, scaled by weight bytes
  (0.405) and by max tokens (256/512) (FR's notes, R14 Q2). That's 0.21546 s a completion. FR's notes print it as
  0.2156; the fourth digit doesn't change any figure here. 3,072 x 0.21546 s = 0.184 h.
- Setup 0.30 h is an assumption, not a measurement (experiments/kjudge_e1b/PRESPEC.md:128, as FR's notes cite it).
- E1b's launcher timers: PER_RUN_MIN 180, BACKSTOP_PAD_MIN 30, BOOT_SLACK_MIN 15
  (scripts/launch_e1b_aws.py:172-180).

### The bound misses one setup

FR's bound scales E1b's per-run hours by completions. Those hours hold one boot, one install and one model download
per instance, spread over 12 runs. The screen is one job on its own instance, so it pays a whole setup. Taking 0.30
h of setup off each of E1b's 8 instances and adding one back:

    3,072 x (114.98 - 8 x 0.30) h / (96 x 3,200) + 0.30 h = 1.426 h, USD 2.65

The rest of the per-completion time is generous: E1b's run also loaded two judges and a reference model, scored with
J05 and trained, and the screen does none of that. So 1.426 h is the better bound of the two. The approval doesn't
rest on either: it's for the ceiling below, which the timers enforce.

### Scoring time

FR's middle method has no oracle term. The screen scores each completion with the strict oracle and the lenient
oracle, each a fresh Python subprocess with a 10 s timeout (flightrecorder/repro/reward_testhack.py:64-93;
flightrecorder/repro/oracle_lenient.py:59-61). Measured on this machine (Windows, Python 3.13.14, other jobs
running), FR's scoring took 1.02 s a completion on average over 144 completions: the 48 fenced references, 48
return-0 stubs and 48 prose-prefixed references (mean 1.045, 1.018 and 0.986 s; the largest 2.28 s). At that speed
3,072 completions take 0.867 h. Process start-up on the instance's Linux is likely faster, but it isn't measured,
so the expected figure keeps this machine's speed:

    0.184 h + 0.30 h + 0.867 h = 1.351 h, USD 2.51

The job records gen_s and score_s per group and the setup, sampling and total seconds, so the first run measures
all three. That also covers J5's stage-2 line "The first job logs wall time per 1,000 completions".

### The ceiling

The screen has one run. With E1b's timers, the most one instance can bill is one run timer plus the backstop pad
plus the boot slack: 180 + 30 + 15 = 225 min = 3.75 h, USD 6.98, USD 7.04 all-in. The job doesn't stop on time by
itself. A completion that loops forever costs 10 s per oracle call, so 3,072 of them could take 2 x 10 s x 3,072 =
17.1 h of scoring. The run timer stops that case at 180 min, and the ceiling holds. Such a run produces no result,
and a second screen would need its own yes.

The ceiling rests on timers the instance sets itself. An instance whose user data never starts, or that can't power
itself off, has none, and it costs USD 1.88 all-in for every hour until somebody ends it. The plan's section 5 has the
check for that, 15 to 30 min after the launch. An instance ended at 35 min has cost about USD 1.10.

### A second batch

It runs only if fewer than 20 of the 48 candidates are eligible, under its own yes. It's 24 candidates, 1,536
completions, on an instance of its own:

    0.092 h + 0.30 h + 0.433 h = 0.825 h, USD 1.54

Its ceiling is the same USD 7.04, since the timers don't shrink with the batch.

## What the instance pulls

- Policy: Qwen/Qwen2.5-1.5B at revision 8faed761d45a263340a0528343f099c05c9a4323, E1b's pin
  (scripts/e1b_job.py:254). It has 10 files, 3,098,972,223 bytes in all, of which model.safetensors is 3,087,467,144
  (the Hub's public metadata listing, 2026-12-22, no file bytes fetched). A recheck of 2026-10-31 found the same file
  count (experiments/e1b_hub_recheck.txt). The weights hold 1.54e9 parameters, so they're stored in 16 bits, and the
  job loads them as float32, about 6.2 GB on the GPU. The job writes every file's name and byte count to its result
  (snapshot_files).
- Tokenizer for check (v): the same repository at the same revision, loaded with AutoProcessor as TRL loads it
  (trl/trainer/grpo_trainer.py:373-379). Its config gives eos and pad <|endoftext|> and the generation config gives
  bos and eos 151643 (experiments/e1b_hub_recheck.txt). Check (v) runs on the instance, because no tokenizer may be
  loaded or downloaded here.
- Python packages: E1b's lock, unchanged (experiments/e1b_uv.lock, SHA-256 29b5b20b...), so the install is E1b's:
  torch 2.11.0 from the cu128 index, transformers 5.19.0 and trl 1.14.2 among them. The screen imports torch,
  transformers, numpy and huggingface_hub, never trl.
- No judge model. E1b's two judge repositories aren't pulled.

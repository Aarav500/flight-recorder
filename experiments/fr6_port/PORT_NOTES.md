# Port notes: FR-6's locked analysis on the AWS CPU runner (launch fr6a)

Written 2026-12-24, after all 36 of FR-6's runs were collected and before anything read an outcome. The port adds no
analysis and holds no result. It starts the frozen program once, unchanged, on the CPU runner
(experiments/cpu_runner/README.md).

DELEGATED 2026-12-24: chosen by the assistant on the author's instruction; the author hasn't read the final text and
can veto it. That covers every choice below. The instruction is "PLs do everything on aws" (2026-12-21) and "Build it
for AWS" (2026-12-24), the second one to building and testing this. Neither is a yes to the launch, which needs the
author's own yes to a question that names FR-6 and its limit, USD 0.50.

## 1. Why

analyze_fr6.py waits up to 30 minutes for 3 GB of free physical memory and 3.5 GB of free virtual memory, and then
stops. On 2026-12-24 at 14:44Z it stopped that way on the author's machine, before it read a run. That machine rarely
has 3 GB free. The memory rule is part of the frozen program and stays.

## 2. What runs

One task, `python -X utf8 -B experiments/fr6_benign_shift/analyze_fr6.py`, from the repository root, without
arguments. It's the command in that file's docstring; `-X utf8` only fixes the text encoding. fr6a_task.py starts it
and checks what's around it. It never reads or prints a count, a p value or a verdict.

Before the command, the task refuses unless:

- every bundled file is the one fr6a_head_record.json names (committed files by LF SHA-256, run files by SHA-256);
- fr6a_task.py, fr6a_needs.py and standin_git.py equal their rows in section 6;
- Python is 3.13.14, numpy 2.4.3 and scipy 1.17.1 (experiments/e1b_pins.json);
- experiments/fr6_benign_shift/out/ doesn't exist, and no earlier try left a record.

After it, the task fails unless the program exited 0, wrote fr6_h6_k0.txt and fr6_h6_k0.json and changed no other
file, was refused nothing by the git stand-in, and labelled its output as the real analysis with 6 planned controls
and 30 planned switch runs. How many of them were usable is in the output itself (meta.runs), so read that before
quoting a result. An output whose record doesn't say "done" isn't used.

## 3. What differs from a run on the author's machine

No file that FR-6's PRESPEC.md pins changes, and nothing is patched in memory. Two things differ.

1. The machine is one AWS instance with Linux. It downloads Python and the two packages before the command starts. The
   program's own Linux branch reads free memory. Its rule for virtual memory hasn't run on this machine type before;
   by Linux's defaults about 7 GB should be free against the 3.5 GB it needs. If that's wrong, the program waits 30
   minutes, reads no run and exits 1.
2. The instance has no git and no history. The program asks git for PRESPEC.md and DEVIATIONS.md as committed at HEAD.
   standin_git.py answers those two requests from the bundled files, and only when their hashes are the ones in
   fr6a_head_record.json. So on the instance the program does NOT talk to real git. Real git made the record on the
   author's machine, and `--check-head` compares it with real git again right before the launch. There it also runs
   the program's own checks of the freeze, the pins and the collected runs against real git.

FR-6's DEVIATIONS.md gets a dated entry that says so, committed before the launch.

## 4. The files that go to AWS

137 single files, 345 MB, go to the private bucket and the instance: 12 committed ones, the record, and 124 under
runs/ that git doesn't hold. Those are E1b's 48 twins with their manifest, and FR-6's launch records, two manifests,
36 results and 36 status copies. The logs and probe files stay on the author's machine.

## 5. Cost and order

One c7i.2xlarge at USD 0.3731 an hour with its disk and address. The task's timeout is 40 minutes: up to 30 for the
program's own wait for memory, and 10 for work that took under a minute in the rehearsal. The rehearsal had as many
runs and steps as the real data, in much smaller files. With setup, padding and boot slack that's 60 billed minutes,
so at most USD 0.3731.

The limit is USD 0.50 for every try together. That leaves no room for a second full launch. A try whose setup failed
before the task started counts from its launch to the first `--collect` that sees the machine gone, plus 5 minutes. So
another try fits only when that `--collect` comes within about 15 minutes.

This money is outside the CPU runner's own total of USD 4.00, as launches phaseb and phasec were. It's inside FR-6's
own line of USD 120, of which its 36 runs and its test run count USD 95.54.

1. Stop any program on the author's machine that would start the same analysis.
2. Commit this folder and the entry in FR-6's DEVIATIONS.md. The entry has to name "launch fr6a".
3. `fr6a_needs.py --record`, then commit fr6a_head_record.json.
4. Put the author's yes in approvals.json, in both cells (`launches.fr6a.words` and `caller_root.words`), and commit
   it. Each cell needs the instruction of 2026-12-21, the new dated quote, and the words "FR-6" and "USD 0.50". The
   check can't tell whether the quote is a yes, so read it.
5. `fr6a_needs.py --check-head`, then `launch_fr6a_aws.py` with `--plan`, `--dry-run`, `--submit`, `--status` and
   `--collect`. If `--submit` ends without saying LAUNCHED, look for an instance named fr-cpu-fr6a_* before trying
   again. A second `--submit` wouldn't know about it.
6. After `--collect`, check that out/fr6a/record.json is there and says "done".

The analysis runs once. If the task fails, its record and log say why, and nothing is launched again without a new
yes. runs/cpu_fr6a/ holds the launch's records and an instance id, and is never committed.

## 6. Hashes

LF SHA-256, printed by `fr6a_needs.py --pins`. The launcher compares them before it starts anything.

ADD experiments/fr6_port/fr6a_task.py f2f464862d60f8219c0aab75faea8f0976512967b9151cae721425980a9d825f 2026-12-24 port file
ADD experiments/fr6_port/fr6a_needs.py ca3f6623a61f1f83665376066743de74b048a2dbc5382c15c683608bdbbc4f6f 2026-12-24 port file
ADD experiments/fr6_port/standin_git.py a203c2ce8222cf6a942797b92261b50125090ac72e6901bd293cde08d772a198 2026-12-24 port file

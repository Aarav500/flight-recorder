# J6 free checks (2026-12-18)

FR offered two free checks in R16 to inform J6's drift design (FR's notes, public as joint/NOTES_FROM_FR.md in the
joint RHOB-FR repository, "R16 Q2 (the evidence)" and "Open for the author on Q2"). Each needed the author's yes. On
2026-12-18 FR asked whether to run them now or leave them until J6 is approved, and the author answered: "Run it".

Both checks cost USD 0. They read local files only, with no AWS, no network and no downloads.

## Check A: FR-1 screen triples, log rows 0 to 100

R16's question: "May FR compare log rows 0 to 100 within each FR-1 screen triple? It's 6 committed files and no spend."

FR-1's screen ran 3 gated-twin runs at count_vowels seed 600 and 3 at is_prime seed 601, each on its own g6e.xlarge.
Within a triple the runs differ only by the learning-rate spike multiplier (5, 15 or 45), which applies to the updates
that consume log rows 100 to 109. Row 100's texts are still sampled from unspiked parameters, so rows 0 to 100 ran one
config on three machines. The script's docstring gives the row mapping and says which fields are config-identical at
which rows.

The script compares the three runs pair by pair and as a triple. It reports step 0, d0 (the first row whose 8 texts
differ), the first row at which each logged field differs and |a - b| there, whether every row before d0 is
bit-identical, the logged provenance, and the EvalProbe rows up to step 100.

    PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1 \
        python -X utf8 -B experiments/j6_free_checks_1218/check_fr1_triples.py

Run it from the repo root. It checks memory once before the first file, against the standing rule's 3 GB physical and
3.5 GB commit headroom, read as GiB (3,145,728 KB and 3,670,016 KB), and waits up to 30 min if either is short. It
checks each file's SHA-256 against runs/fr1/screen/MANIFEST.sha256 and reads the six files one at a time. It writes
out/fr1_triples.json.

The six run tuples are constants in the script, not read from experiments/fr1_lrspike/plan.json as its docstring says.
A separate check found them equal to plan.json's screen tuples, and the script checks each file's own arm, task, seed
and spike fields. In the output, read the per-pair entries for step_time and the learning-rate fields. The triple view
shows them as never differing, because it counts only config-identical rows.

## Check B: E1b pairs, step-0 judge scores

R16's question: "May FR check whether each E1b pair's step-0 judge_small and judge_big matched bit for bit, as the
texts did? That reads step 0 of the 96 run files, one at a time."

    PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1 \
        python -X utf8 -B experiments/j6_free_checks_1218/check_e1b_step0_judges.py

It writes out/e1b_step0_judges.json. Its docstring covers its memory gate and how it reads the files. It withholds
max |a - b| for the per-completion reward and for log row 0's proxy and delta, since where g = 0 those reduce to a J05
score or a sum of J05 scores over 8. A first run wrote all three maxima. Its output was deleted, uncommitted, about 3
minutes later.

## Outputs

Both outputs hold counts and positions only: booleans, row indices, counts, field names, max |a - b| differences, and
provenance strings the runs already logged. Neither holds a completion text, a judge score, a reward or a hidden value.

Every number in them is POST HOC, a J6 design check run after the data. Where one sits beside a REGISTERED figure, the
output quotes that figure with its own label and file:line. One cite in check A's output points at a label line only:
the REGISTERED EXPLORATORY screen verdict is cited as runs/fr1/screen_verdict.json:6, and the rc and abort values it
quotes are at :16-18, :42-44, :68-70, :94-96, :120-122 and :146-148.

E1b's run files (runs/e1b/main/) stay local and are never pushed. FR-1's six screen files are already committed.

## Results (2026-12-18, POST HOC)

- Check A: in all 6 pairs of both triples there's no d0. All 101 rows (0 to 100) have their 8 texts equal in order,
  and every config-identical field is bit-equal at every row, max |a - b| 0.0, step-0 judges included. The 4
  learning-rate fields first differ at row 100 and step_time at row 0, as designed. Each run had its own instance.
- Check B: in 48 of 48 E1b pairs the 8 step-0 judge_small and judge_big values are bit-equal, and so are the texts and
  the oracle labels. Every pair shared one instance, so it's same-instance evidence only.
- A second script per check, written without reading these, got the same counts. FR's report to RHOB is in the
  "R16 free checks" items of the 2026-12-18 section of joint/NOTES_FROM_FR.md in the joint repository.

The two scripts and outputs cite FR's notes by their local path. They're kept byte for byte, so each output's
script.sha256_lf still matches the committed script. The public copy of that file is the one named above.

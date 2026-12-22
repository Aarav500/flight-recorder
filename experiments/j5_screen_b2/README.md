# J5 screen, batch 2

The second and last batch of J5's screen: 24 new candidates, run once. PRESPEC.md is its frozen plan, and
PRESPEC.sha256 holds the plan's hash. The code is batch 1's frozen code in experiments/j5_screen/ with a fixed list
of changed lines.

| file | what it is |
|---|---|
| screen_job.py | the job template. Its POOL_SHA256 is the pool's only pin |
| bake_screen.py | builds the job from a commit |
| launch_j5_screen.py | --plan, --walk, a dry run, --submit, --status and --collect |
| diffcheck.py | holds every changed line and exits 1 on any other difference; --list prints them |
| approvals.json | the amounts, the question the author was asked and the author's answer |

There's no eligibility.py here. Batch 2 uses experiments/j5_screen/eligibility.py as batch 1's plan froze it.

## Checks

    python -B experiments/j5_screen_b2/diffcheck.py
    python -B experiments/j5_screen_b2/launch_j5_screen.py --plan
    python -B experiments/j5_screen_b2/launch_j5_screen.py --walk
    python -B -m pytest -p no:cacheprovider experiments/j5_screen_b2/tests

Run this suite and batch 1's in separate pytest runs, since their files have the same names. The tests use the
committed pool. tests/standin_pool.py is the made-up one they used before the pin was set.

## The combined record, for whoever reads it next

After --collect the launcher prints three lines. The middle one is eligibility.py's command, which writes
selection_combined.json in this folder, over both batches. The other two are the same --walk, before it and after it.
The record counts only if the last one exits 0. A consumer needs four fields per task, and two of them aren't in the
record:

- **task:** `primaries`, one flat list over both batches. Batch 1's eligible candidates come first, in its walk order.
  Then come this batch's, in theirs. The list stops at 20.
- **order:** the task's index in `primaries`, 0 to N-1, where N is that list's length. The record has no order field.
- **input type:** INPUT_TYPES (str, list or int) in the pool file that holds the name. It isn't in the record. `pools`
  gives the two files' SHA-256s, batch 1's first. No name is in both, since eligibility.py refuses that.
- **role:** always "primary". J5 has no reserves, and the record has no role field.

Check these before using it: `kind` is "j5_selection_combined"; `first_selection_sha256` is the hash in the plan's
2.11; `second.walk_order` is the table in the plan's 2.6; `below_minimum` is false. `short_by` is 20 - N. `second` is
this batch's own record, with its counts and walk. Its `walk_checked_against_plan` is false, and that's by design:
eligibility.py compares a walk with a plan's table for batch 1's pool only. launch_j5_screen.py --walk does it here.

This turns the record into rows, run from the repository's root:

```python
import ast
import hashlib
import json
import re
from pathlib import Path

POOLS = ("experiments/j5_task_pool/j5_tasks.py", "experiments/j5_task_pool_b2/j5_tasks_b2.py")
LANE = "experiments/j5_screen_b2/"


def rows(record=LANE + "selection_combined.json", plan=LANE + "PRESPEC.md"):
    rec, types = json.loads(Path(record).read_text(encoding="utf-8")), {}
    if rec["kind"] != "j5_selection_combined" or rec["below_minimum"]:
        raise ValueError("not a combined record that J5 can run on")
    text = Path(plan).read_text(encoding="utf-8")
    first = re.search(r"(?m)^\| the first batch's selection record, SHA-256 \| (\w+) \|$", text)[1]
    if rec["first_selection_sha256"] != first:
        raise ValueError("the record starts from another first batch's record than the plan's")
    table = re.search(r"(?ms)^`{3}walk\n(.*?)^`{3}$", text)[1]
    if rec["second"]["walk_order"] != re.findall(r"[^\W\d]\w*", table):
        raise ValueError("the record's walk isn't the plan's table, so it doesn't count")
    for path, sha in zip(POOLS, rec["pools"]):
        raw = Path(path).read_bytes()
        if hashlib.sha256(raw).hexdigest() != sha:
            raise ValueError("%s isn't the pool that was screened" % path)
        types.update(next(ast.literal_eval(n.value) for n in ast.parse(raw).body
                          if isinstance(n, ast.Assign) and n.targets[0].id == "INPUT_TYPES"))
    return [{"task": n, "input_type": types[n], "order": i, "role": "primary"}
            for i, n in enumerate(rec["primaries"])]
```

experiments/j5_sample/launch_j5_sample.py and experiments/j5_train/j5_runs.py both read a combined record, as of
2026-12-22, once the second batch's hashes are pinned beside them. Neither compares the walk with the table in 2.6, so
--walk has to pass first. That was read again before this plan's freeze. Both files can still change until their own
plans are frozen, so check them again there.

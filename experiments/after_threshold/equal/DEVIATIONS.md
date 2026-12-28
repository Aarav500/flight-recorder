# Changes to the equal-damage plan

`PRESPEC.md` stays as it was frozen. Each change since then has a dated line here.

## 2026-12-28: more machines for the last 48 runs, and a repair to the pilot's reader

Made while the pilot's 16 runs were still training. Nobody had seen a pass rate, an answer or a score from them, only
their step numbers.

1. **12 machines for the last 48 runs, with 4 runs each.** The plan had 6 with 8 each. The author asked for it, to
   have the runs sooner. The 64 runs, their seeds and order, the job, the pilot's rule and the test are the same, and
   machines 0 and 1 keep the lists they started with. This changes section 7's step 3.
2. **6 repeats at most, and not 8.** More machines have more start-up and shut-down time to allow for, so 8 repeats
   would no longer fit in USD 428. The most it can cost is USD 422.35: 92.92 for the pilot, 287.20 for the 12 machines
   and 42.23 for 6 repeats. If more than 6 runs crash, the ones past the sixth are lost and named. This changes
   section 3's "8 repeats at most" and section 7's cost table.
3. **`equal/read.py --pilot` is repaired.** It looked up the pilot's machines in a list whose form had changed before
   the freeze, so it would have stopped with an error before it opened any file. It now takes machines 0 and 1 from
   `equal/study.py`, as the launcher does. No rule or number in it changed. No test had run the whole command, and two
   do now.
4. **The launcher's check on launch records.** The shared launcher wants 8 runs on every machine. `kit.py` now asks
   that each machine holds its own list whole, which is the same for a machine with 8.

The author's words are in `approvals.json`. The new LF SHA-256 of every file that changed:

| Date | File | LF SHA-256 |
|---|---|---|
| 2026-12-28 | `experiments/after_threshold/kit.py` | `f2a05318e7e221310850d91449e20ea40e392fd6220d9a3663b07d059a737b9a` |
| 2026-12-28 | `experiments/after_threshold/equal/study.py` | `1cb0e835ccfd427c3c86c83b50eb0f42669e25aca1be4998a068c7b70350cbd0` |
| 2026-12-28 | `experiments/after_threshold/equal/read.py` | `242b4f52d72a9d3657e4803753c537a6fc40fd96718d7bd151071d2dd1df3115` |
| 2026-12-28 | `experiments/after_threshold/tests/test_kit.py` | `49b2394e12192852f090bd1c66dc44d90c90abc127b261cea68628d71a080319` |
| 2026-12-28 | `experiments/after_threshold/tests/test_launch.py` | `126d6535835fe16a18fd83c219d70d2c5ed9cbd49f33e28c16bf538818711da3` |
| 2026-12-28 | `experiments/after_threshold/tests/test_read.py` | `e18d327533ebf4991797346c44350a8b338ecbc0cb7a3d12f8f10ba8ce39fcfc` |

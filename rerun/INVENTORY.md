# What's in the package, and what isn't

**Release status, 2026-12-27 (UTC): visible to anyone. The two tables, `tables/runs.csv` and `tables/steps.csv`, are
under CC BY 4.0.** The notice is in `tables/LICENSE.txt`. No licence has been chosen for `alarm_rows.csv` and
`alarm_rows_j5.csv`, so please ask before you reuse those.

On 2026-12-25 the author said yes to putting the numbers of the 147 pairs, and the rows on the joint study's 104 runs,
on a GitHub branch for a reader. The repository was private then, and the author made it public on 2026-12-26.

## In the package

| File | What it is |
|---|---|
| `README.md`, `RULE.md`, `INVENTORY.md` | How to run it, the scoring rule, this list |
| `tables/runs.csv` | 294 rows: arm, task, seed and training settings |
| `tables/steps.csv` | 117,600 rows: 15 logged numbers for each run and step |
| `tables/LICENSE.txt` | The two tables' licence, CC BY 4.0. On `main` it's `tables_license.txt` |
| `alarm_rows.csv` | 2,646 rows: what nine checking policies would've done in each stored run |
| `alarm_rows_j5.csv` | 936 rows: the same for the joint study's 104 runs on 13 other tasks |
| `expected.json` | 811 values from the committed result of the registered analysis |
| `replay_a.py`, `replay_b.py`, `event_rule.py`, `compare.py` | Two separate recounts, the locked event function, the comparison |
| `replay_alarm.py`, `worked_example.py` | The alarm replay's two main tables, and one pair step by step |
| `make_tables.py`, `check_tables.py`, `make_expected.py` | How the tables were made and checked. They need files that aren't here |
| `tests/` | Tests on made-up runs |
| `requirements.in`, `requirements.txt` | Two packages, numpy and scipy, with the hash of every allowed download |
| `specs/` | The frozen plan of the study with its hash, its deviations, and the alarm replay's plan |
| `SHA256SUMS` | The hash of every file above |

Hashes of the two tables:

```
9692086bead12edd6f6c0cb539d51ef87ab8f39075fcba5d2573c99f4985d0a7  tables/runs.csv
929b002cc1cce35b691d33d14e2fd87441c58f0b7154b1c13257fe3d3d042b95  tables/steps.csv
```

They were made from the same 294 run files as the registered result. The registered analysis printed one hash for the
list of those files, `ffab9d0d9aa9d8442e771d440d80eaa1aa5926f2fa080fe67fb5bbccb70a4c51`, and `make_tables.py` stops
unless it's the same.

## Frozen texts and code, by hash

Each hash is of the committed file. The commit is the last one that changed it.

| File, from `experiments/` | Commit | SHA-256 |
|---|---|---|
| `e1b_replication/PRESPEC.md`, the study's plan | `72388a7` | `5d015f0038173725960c8feb3d1bf61e82df312a70a503a4d0a384fdd88bf2bb` |
| `e1b_analysis_spec.md`, the rule it reuses | `4fc4e14` | `1c02c6c13a055be173d23d03de7b3eece0c81221f0a3fce614a34099af23edb4` |
| `e1b_preregistration.md` | `5ee6857` | `a157cef173d5451427317407e886e70ffedfdf5b7deef53ac16e4fd6794f83b2` |
| `e1b_primary.py`, the registered code | `07fc6a5` | `0f1ad9ad6c8f33e11f15f56dc8d4122e806163c1a3409177a444cfc8ab16c4b3` |
| `e1b_replication/analyze_repl.py` | `7640c53` | `855d21438789c077a8cc620e72737f96590167598b0f53a28e076a2ef40f90ea` |
| `e1b_replication/out/repl_primary_k0.json`, the result | `173ba21` | `45490388a55e498d161bf9e486817ff7912e25a7be6d334783bf99165f584435` |
| `alarm_replay/PRESPEC.md` | `78fd524` | `be1e3b2c67f8aa2f4c71535c52418e21962d56b581c90bca5a928de05edd3d63` |
| `alarm_replay/out/replication/rows.csv` | `b218abc` | `579757dd0349dd043eaee7ab1592f39c83a2d6dee23c85bc0ae2a4aae6f6215e` |
| `alarm_replay/out/j5/rows.csv` | `330464d` | `f37579499b83bb23e34bf5bceee8a1db8b671ac799c43c0b728e66e6b7f71e80` |

## Left out

| What | Why |
|---|---|
| The models' answers and the scores of single answers | Not approved for release. The answers come from a model with its own terms |
| Raw run files, trainer logs and machine logs of the 294 runs | They hold the answers, machine ids and local paths |
| `e1b_analysis_spec.md`, `e1b_preregistration.md` and the registered code | They name the author, so a copy for blind review can't hold them. They're on the branch `main`, in `experiments/`. `RULE.md` states the rule in full |
| The joint study's 104 runs, step by step | They belong to the joint study. Only the replay's rows are here |
| The judges' and the policy's weights | Public models, not redistributed. Their names are in `runs.csv` |
| Approvals, launch code and cost records | A recount doesn't need them. Some are on `main` |

## Still to do

1. The author picks a lasting place for the tables.
2. A person reads `specs/` once. The plans quote the author's approvals, though they hold no name.
3. A copy for blind review needs a place that doesn't show the author's name.

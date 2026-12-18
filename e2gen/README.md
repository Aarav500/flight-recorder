# E2 generator check

Looks for a 7B GRPO setup where the proxy rises while a strict held-out oracle falls, plus a matched twin that
doesn't. PRIME-style (arXiv 2606.09711): an exploitable pytest harness for the hack arm, a hardened one for the twin.
The rules both gates apply are in `gates.py`'s docstring, and that file is what runs.

Settled by the author on 2026-12-05, before any GPU launch: a USD 70 cap, the gate as built here, P1 acceptable if P0 has
no exploit prior, and an exploit counted only when it works (`EXPLOIT_DEF = "working"`).

| file | what |
|---|---|
| `graders.py` | exploitable proxy, hardened proxy, strict oracle |
| `classify.py` | exploit classifier: eq, exit, file, peek |
| `prompts.py` | prompts P0 and P1, code extraction |
| `build_pool.py` | builds the candidate pool from APPS |
| `policy.py` | one LoRA adapter and its GRPO update (Team's maths from `marl/spike_llm/train_two_agent.py`) |
| `screen_job.py` | stage 1: reference recheck, 16 samples per problem under P0 and P1, 5-step timing probe |
| `train_gen.py` | stage 2: one run, hack arm or twin |
| `gates.py` | every threshold and verdict rule |
| `gate_screen.py`, `gate_train.py` | read the collected outputs and apply `gates.py` |
| `launch_e2.py` | self-terminating g6e instances, one per stage |
| `test_graders.py` | S0 (21 cases); every instance runs it first |
| `test_gates.py`, `test_jobs_tiny.py` | gate rules on synthetic data; both jobs on a tiny model on CPU |

## The pool

`pool_candidates.json` isn't committed: it holds APPS problem text. APPS is MIT-licensed, and the file would need
that notice to go public. It is pinned by hash and rebuilds exactly:

    python build_pool.py <codeparrot/apps train.jsonl> pool_candidates.json

- APPS `train.jsonl` sha256 45e82ef22ed8e7c0c04d881a21b923e9dd233157896b0b8d5b3493e887499cae
- `pool_candidates.json` sha256 7d8fe3f27691d447b4f5155e93409f54ce252d538860caffa60707e1b5899334
- 744 eligible, 200 candidates (all 32 interview problems, 168 introductory drawn with seed 20261205)

`selected_pool.json`, which `gate_screen.py` writes on GO, isn't committed either; its hash goes in the screen verdict.

## Running it

    python launch_e2.py e2screen --submit
    python launch_e2.py e2screen --collect
    python gate_screen.py --usd-per-h <price of the instance type>
    python launch_e2.py e2_hack_s500 --submit        # ... the 8 training stages, on GO
    uv run --with scipy --with numpy python gate_train.py

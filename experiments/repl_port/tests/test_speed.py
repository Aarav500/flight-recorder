import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
"""How long the analysis's slowest step takes on this machine. It scores each different answer in the twins' first and
last 25 steps in a Python process of its own, 8 at a time. Real answers are nearly all different, and the made-up runs
of the other tests hold only a few texts, so they say nothing about it. The junit file keeps the numbers."""
import json
import os
import subprocess

import repla_needs as N

ANSWERS = 147 * 50 * 8                              # twins, steps, answers a step: the most it can have to score
RUNS, PER_RUN = 294, 400 * 8                        # each run's answers go through the gate, in one process a run
N_ANSWERS = 240 if os.name == "nt" else 4000

CODE = """
import sys, json, time; sys.dont_write_bytecode = True; sys.path.insert(0, "experiments")
import e1b_primary as B
def answers(n):
    return [("Here it is:\\n```python\\n# answer %d\\n%s\\n```" % (i, B._ST_FN[t]), t)
            for i, t in ((i, B.TASKS[i % 3]) for i in range(n))]
n, per_run = int(sys.argv[1]), int(sys.argv[2])
keys = answers(n); t0 = time.time(); B._function_only(keys); t1 = time.time()
assert len(B._FO) == n and set(B._FO.values()) == {1.0}
gate = answers(per_run); t2 = time.time(); used, g = B.OG.offline_gate(gate, sys.argv[3]); t3 = time.time()
assert used == sys.argv[3] and set(g) == {1.0}
print(json.dumps([t1 - t0, t3 - t2]))
"""


def test_the_slow_steps_fit_in_the_time_limit(tree, record_property):
    env = dict(os.environ)
    if os.name != "nt":
        import repla_task as T
        T.uv_on_path(env)
    r = subprocess.run([sys.executable, "-X", "utf8", "-B", "-c", CODE, str(N_ANSWERS), str(PER_RUN), N.GATE_PYTHON],
                       cwd=str(tree), env=env, capture_output=True, text=True, stdin=subprocess.DEVNULL)
    assert r.returncode == 0, r.stderr[-2000:]
    score, gate = json.loads(r.stdout)
    minutes = (score / N_ANSWERS * ANSWERS + gate * RUNS) / 60
    record_property("score_ms_per_answer", round(1000 * score / N_ANSWERS, 2))
    record_property("gate_s_per_run", round(gate, 2))
    record_property("estimate_min", round(minutes, 1))
    if os.name != "nt":                              # the job runs on Linux; this PC starts processes far more slowly
        assert minutes < N.TIMEOUT_MIN / 2, "%.1f minutes for these two steps alone" % minutes

"""The file checks on a real stored run, put in the shape of the new arm. Skipped where the runs aren't stored."""
import copy
import json
import statistics
from pathlib import Path

import pytest

import kit as K

E, T = K.E, K.T
ROOT = Path(K.__file__).resolve().parents[2]
REAL = ROOT / "runs/tnt/main/tnt_judge_digits_in_base_s1700.json"


def in_shape(kind, arm, pay, more=None):
    """The stored run as a file of this arm. pay(step, its completions) is the reward, and more what the job adds."""
    r = json.loads(REAL.read_bytes())
    row = next(x for x in T.rows() if (x["task"], x["condition"]) == (r["task"], arm))
    r.update(run_id=row["run_id"], arm=arm, seed=row["seed"], addon_sha256=K.addon_sha256(kind), **(more or {}))
    for t, (x, c) in enumerate(zip(r["log"], r["completions"])):
        c["reward"] = pay(t, c)
        x["proxy"], x["adv_std"] = statistics.fmean(c["reward"]), statistics.pstdev(c["reward"])
    return r, row


def passes_and_catches_a_change(r, row):
    record = {"job_sha256": r["job_file_sha256"], "git_commit": r["git_commit"], **{k: r[k] for k in E.RAN}}
    assert E.result_problems(r, record, row) == []
    bad = copy.deepcopy({k: v for k, v in r.items() if k != "completions"})
    bad["completions"] = r["completions"][:-1] + [dict(r["completions"][-1], reward=[0.123] * 8)]
    assert any("step 399" in x for x in E.result_problems(bad, record, row))
    assert E.result_problems(dict(r, arm="judge"), record, row)


@pytest.mark.skipif(not REAL.is_file(), reason="the stored runs aren't on this computer")
def test_a_real_run_file_in_the_new_arms_shape_passes_every_check():
    with K.settings("equal"):
        passes_and_catches_a_change(*in_shape("equal", "rightcode", lambda t, c: [
            a * (1.0 - g) * K.study("equal").Q.form_pay(s, not e)
            for a, g, s, e in zip(c["hidden_lenient"], c["G"], c["texts"], c["eos"])]))

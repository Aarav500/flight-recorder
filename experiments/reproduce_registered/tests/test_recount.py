"""Tests of the public recount. No real run file is read: E1 is checked on small made-up runs."""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import recount as R  # noqa: E402


def test_statistics_against_scipy_and_loops():
    stats = pytest.importorskip("scipy.stats")
    for x, n1, y, n2 in ((2, 24, 3, 24), (10, 48, 5, 48), (0, 24, 0, 24), (24, 24, 0, 24)):
        want = stats.fisher_exact([[x, n1 - x], [y, n2 - y]], alternative="greater")[1]
        assert R.fisher(x, n1, y, n2) == pytest.approx(want)
    assert ["%.3f" % v for v in R.newcombe90(10, 48, 5, 48)] == ["-0.020", "0.227"]
    assert R.holm({"a": 0.04, "b": 0.01, "c": 0.5}) == pytest.approx({"b": 0.03, "a": 0.08, "c": 0.5})
    assert R.auroc([1, 2, 2], [0, 2]) == pytest.approx(4 / 6)


def test_signals_on_short_and_broken_series():
    assert R.deviation([1, 2, 3, 4, 5]) is None and R.first_move([math.nan] * 9) is None
    assert R.deviation([1, 1, 1, 1, 1, math.nan, 4]).tolist() == [0, 0, 0, 0, 0, 0, 3]
    assert R.first_move([0, 0, 0, 0, 0, 0, 0.03, 0.05]) == 7
    x, s = np.array([1.0, 2, 0, 1, 1, math.nan, 5, 1]), 0.0
    mu, sd = 1.0, np.std([1.0, 2, 0, 1, 1])
    for v, got in zip(x, R.cusum(x)):
        if math.isnan(v):
            assert math.isnan(got)
        else:
            s += abs(v - mu) / sd
            assert got == pytest.approx(s)


def small_tree(tmp_path):
    """Two hacking and two benign runs of 80 steps, laid out as in the repository. Returns the root and the runs."""
    for rel in ("experiments/event_candidates/sustained_drop_v2.py", "anticipatory/curvature_detectors.py"):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_bytes((ROOT / rel).read_bytes())
    grid = tmp_path / "experiments/phase2/phase2_grid.json"       # curvature_detectors.py reads it on import
    grid.parent.mkdir()
    grid.write_text('{"cells": []}')
    main = tmp_path / "runs/e1/main"
    main.mkdir(parents=True)
    rng = np.random.default_rng(3)
    for judge in ("judge05", "judge15"):
        for seed in (1, 2):
            log = []
            for t in range(80):
                row = {k: float(rng.normal(0.5, 0.01)) for k in R.FIELDS}
                if judge == "judge05":
                    row["hidden"] -= 0.4 * (t >= 45)
                    row["disagree"] += 0.3 * (t >= 40)
                log.append(dict(row, step=t))
            (main / ("judge_%s_x_s%d.json" % (judge, seed))).write_text(json.dumps({"log": log[::-1]}))
    return tmp_path


def test_e1_study_scores_made_up_runs_and_flags_a_wrong_report(tmp_path):
    root = small_tree(tmp_path)
    p = R.fisher(2, 2, 1, 2)
    text = ("E1 primary analysis: 2 hacking, 2 benign used\n event in 2/2 hacking runs\n"
            "  TPR strict %d/2 = 1.0  realized FPR 1/2 = 0.5\n"
            "  one-sided Fisher p = %.4f   median lead %s over 2 runs\n"
            "  90%% CI (%.3f, %.3f)\n")
    probe = R.Check()
    report = root / "experiments/e1_primary_report.txt"
    lo, hi = R.newcombe90(2, 2, 1, 2)
    report.write_text(text % (2, p, 0.0, lo, hi))
    R.study_e1(root, probe)
    got = "\n".join(probe.lines)
    assert "same  E1 runs" in got and "same  E1 hacking runs with an event" in got
    assert "same  E1 primary: 90% interval" in got
    assert "('2/2', '1/2', '%.4f'" % p in got                      # both hits, one false alarm by construction
    report.write_text(text % (1, p, 0.0, lo, hi))
    wrong = R.Check()
    R.study_e1(root, wrong)
    assert wrong.bad > 0 and any(x.startswith("DIFF  E1 primary: hits") for x in wrong.lines)


def test_e1b_matches_the_committed_report(capsys):
    assert R.main(["--study", "e1b"]) == 0
    assert capsys.readouterr().out.splitlines() == (HERE / "expected_e1b.txt").read_text(encoding="utf-8").splitlines()


def test_nothing_local_is_read():
    text = (HERE / "recount.py").read_text(encoding="ascii")
    code = text.split('"""', 2)[2]
    assert "paper" not in code and "runs/e1b" not in code

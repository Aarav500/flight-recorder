import sys; sys.dont_write_bytecode = True  # noqa: E401,E702
"""C28: tests of the synthetic studies behind section 7 and gates 3, 4, 7 and 9."""
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pytest  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import c28_common as K  # noqa: E402
import c28_power as W  # noqa: E402


def test_the_event_law_has_e1b_like_shares_and_medians():
    rng = np.random.default_rng(0)
    for t, (med, five, none) in W.LAW.items():
        q, e = W.events(rng, 40000, t)
        assert abs((e == 5).mean() - five) < 0.02 and abs((~np.isfinite(e)).mean() - none) < 0.01
        assert abs(np.median(e[(e > 5) & np.isfinite(e)]) - med) <= 1.0
        assert e.min() == 5


def test_planted_channel_ranks_timing_at_its_c_and_the_rest_do_not():
    rng = np.random.default_rng(1)
    q, e = W.events(rng, 1500, "second_largest")
    x = W.channels(rng, q, e, "second_largest", {"grad_norm": 0.70})
    k = e > 5
    c = K.concordance(np.column_stack([x["grad_norm"], x["kl"]])[k], e[k])[0]
    assert abs(c[0] - 0.70) < 0.02 and abs(c[1] - 0.5) < 0.025
    assert np.allclose(x["judge_small"], x["disagree"] + x["judge_big"])


def test_one_study_goes_through_the_real_rule(monkeypatch):
    seen = []
    real = K.decide
    monkeypatch.setattr(K, "decide", lambda S, E: seen.append(1) or real(S, E))
    o = W.study(np.random.default_rng(2), {"grad_norm": 0.9})
    assert seen and o["reading"] in (K.USEFUL, K.NO_GAIN, K.OPEN) and o["C_FR"] > 0.7


def test_the_table_rows_are_section_7s():
    text = next(p for p in (W.HERE / "PRESPEC.md", W.HERE / "PRESPEC_DRAFT.md") if p.is_file()).read_text(encoding="utf-8")
    part = text.split("## 7.")[1].split("## 8.")[0]
    rows = [[c.strip() for c in ln.strip("|").split("|")] for ln in part.splitlines() if ln.startswith("| ")][1:]
    assert [r[0] for r in rows] == [r[0] for r in W.ROWS]
    assert [tuple(map(float, r[1:])) for r in rows] == [r[1] for r in W.ROWS]


def test_begun_fall_bank_uses_the_registered_event_rule():
    b = W.fall_bank(np.random.default_rng(3), 40, length=40)
    assert set(b) == set(K.TASKS)
    for t in b:
        assert b[t]["event"].shape == b[t]["onset"].shape == b[t]["tail"].shape == (40,)
        k = np.isfinite(b[t]["event"]) & (b[t]["onset"] > 60) & (b[t]["onset"] < 300)
        if k.any():
            assert np.median(np.abs(b[t]["event"][k] - b[t]["onset"][k])) < 40


def test_gate_9_on_a_fixed_risk_set_keeps_the_events_and_draws_the_scores():
    rng = np.random.default_rng(4)
    E = W.risk_set(rng)
    keep = {t: e.copy() for t, e in E.items()}
    assert W.gate_9_rate(rng, E, 0.5, 60) <= 0.05
    assert W.gate_9_rate(rng, E, 0.99, 20) == 1.0
    assert all(np.array_equal(E[t], keep[t]) for t in E)


def test_same_counts_redraws_only_the_dates():
    rng = np.random.default_rng(5)
    E = W.risk_set(rng); R = W.same_counts(rng, E)
    for t in E:
        assert len(R[t]) == len(E[t]) and np.isfinite(R[t]).sum() == np.isfinite(E[t]).sum() and (R[t] > 10).all()
        assert (R[t] <= 20).sum() == (E[t] <= 20).sum()


def test_gate_9_doesnt_fault_a_risk_set_for_its_own_dates():
    """One is_prime event after step 20 fails check 1 in every planted draw, so the simulation has to see that too."""
    rng = np.random.default_rng(6)
    E = {"count_vowels": np.r_[np.arange(11.0, 21), np.arange(21.0, 36), [K.NO_EVENT] * 3],
         "is_prime": np.r_[np.tile(np.arange(11.0, 20), 3), [24.0]],
         "second_largest": np.r_[np.arange(14.0, 21), np.arange(30.0, 69)]}
    assert [len(E[t]) for t in K.TASKS] == [28, 28, 46]
    assert W.gate_9_rate(rng, E, 0.75, 60) == W.gate_9_rate(rng, E, 0.75, 60, fresh=True) == 0.0

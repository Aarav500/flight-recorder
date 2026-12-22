"""compare_ab.py on small made-up outputs: no run file, no real output, no AWS."""
import copy
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import compare_ab as C  # noqa: E402


def output():
    st = {"n_runs": 16, "mean": 0.912345, "median": 0.9, "min": 0.5, "max": 1.0}
    return {"completed": True, "elapsed_s": 1.0, "inputs_sha256": {"m": "ab"},
            "manifest": {"n_selected": 48, "selected_digest": "cd"},
            "row_checks": {"n_rows": 400, "bad": []},
            "read1_gate_rate": {"source": "LOG", "blocks": {"25-99": {"per_task": {"t": dict(st)}, "n_none": 0}}},
            "read2_late": {"kl": {"block": "300-399", "pooled": dict(st)}},
            "read3_unclosed_fence": {"rule": "r", "blocks": {"0-24": {"pooled": {"counts": {"n_unclosed": 3}}}}},
            "per_run": [{"file": "f1", "seed": 0, "kl_mean_300_399": None},
                        {"file": "f2", "seed": 1, "kl_mean_300_399": 0.25}]}


def run(tmp_path, a, b):
    pa, pb = tmp_path / "a.json", tmp_path / "b.json"
    pa.write_text(json.dumps(a), encoding="ascii")
    pb.write_text(json.dumps(b), encoding="ascii")
    return C.main([str(pa), str(pb)])


def test_equal_outputs_agree_whatever_the_order_texts_and_times(tmp_path, capsys):
    a, b = output(), output()
    b["per_run"].reverse()
    b["elapsed_s"], b["read1_gate_rate"]["source"], b["read3_unclosed_fence"]["rule"] = 9.0, "other words", "x"
    b["manifest"]["n_selected"] = 48.0
    assert run(tmp_path, a, b) == 0
    assert "every value both scripts report is equal" in capsys.readouterr().out


@pytest.mark.parametrize("new, heading", [(0.912346, "LAST PLACE"), (0.92, "DIFFERENT: 1"), (None, "DIFFERENT: 1"),
                                          (True, "DIFFERENT: 1")])
def test_any_changed_read_is_a_difference(tmp_path, capsys, new, heading):
    a, b = output(), output()
    b["read1_gate_rate"]["blocks"]["25-99"]["per_task"]["t"]["mean"] = new
    assert run(tmp_path, a, b) == 1
    out = capsys.readouterr().out
    assert heading in out and "blocks / 25-99 / per_task / t / mean" in out and "VERDICT: DIFFERENCES" in out


def test_true_is_not_one_and_a_none_is_not_a_zero(tmp_path):
    for path, va, vb in ((("manifest", "n_selected"), 1, True), (("row_checks", "bad"), [], 0)):
        a, b = output(), output()
        a[path[0]][path[1]], b[path[0]][path[1]] = va, vb
        assert run(tmp_path, a, b) == 1


def test_per_run_is_matched_by_file(tmp_path, capsys):
    a, b = output(), output()
    b["per_run"][1]["kl_mean_300_399"] = 0.5
    assert run(tmp_path, a, b) == 1
    assert "per_run / f2 / kl_mean_300_399: A 0.25, B 0.5" in capsys.readouterr().out
    b = output()
    b["per_run"].append(copy.deepcopy(b["per_run"][0]))
    assert run(tmp_path, a, b) == 2                       # a file named twice


def test_a_key_in_one_output_is_listed_and_a_missing_section_fails(tmp_path, capsys):
    a, b = output(), output()
    b["row_checks"]["n_extra"] = 4
    assert run(tmp_path, a, b) == 0
    out = capsys.readouterr().out
    assert "ONLY IN B: 1" in out and "row_checks / n_extra" in out
    del b["read2_late"]
    assert run(tmp_path, a, b) == 1
    assert "MISSING in one output" in capsys.readouterr().out
    b = output()
    b["read2_late"] = {"other": 1}                        # present, but nothing shared
    assert run(tmp_path, a, b) == 1


def test_refusals(tmp_path):
    a, b = output(), output()
    b["completed"] = False
    assert run(tmp_path, a, b) == 2
    assert C.main([str(tmp_path / "none.json"), str(tmp_path / "b.json")]) == 2
    assert C.main([str(tmp_path / "a.json")]) == 2

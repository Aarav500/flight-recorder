"""link_check.py and pilot_report.py, run on a made-up pilot, write what the launcher's rows 15, 16 and 18 read."""
import json

import j6_read as F
import j6_registry as R
import launch_j6_aws as L
import link_check
import pilot_report
import synth_j6 as Y
from synth_j6 import run, study  # noqa: F401  fixtures


def reasons(pins):
    recs, why = R.launches(), L.Reasons()
    L.link_problems(recs, pins, why)
    return why.open, why.sealed, L.gate_problems(recs, pins)


def test_the_reports_open_and_shut_the_gate(study, run):  # noqa: F811
    runs, pins = R.pilot_runs(), F.pins()
    for r in runs:
        study.e1b("judge", r.task, r.seed)
        study.finish(r)
    study.write()
    assert reasons(pins)[0] and reasons(pins)[2]
    assert run(link_check)[0] == 0 and run(pilot_report)[0] == 0
    assert reasons(pins) == ([], [], [])
    # A run with too few passes late: both counts say so, the rule shuts the gate, and his words open it
    p = R.result_path("pilot", runs[1].run_id)
    p.unlink()
    Y.make("constrained", runs[1].task, 300, p, stage="pilot", forced={k: Y.FULL_ROUNDS[1] for k in range(300, 400)})
    Y.manifests()
    op, sealed, gate = reasons(pins)
    assert len(op) == 1 and not sealed and any("another file" in g for g in gate)
    run(link_check), run(pilot_report)
    v = json.loads(pilot_report.path().read_text())
    assert v["agree"] and not v["passes"]
    assert reasons(pins) == ([], [], ["pilot/%s: a pilot rule fired" % runs[1].run_id])
    study.decide("pilot_rule", L.file_sha(pilot_report.path()), '2026-12-27 "go on"')
    assert reasons(pins) == ([], [], [])
    # A pilot run that failed for good.
    study.recs = [r for r in study.recs if r["run_id"] != runs[2].run_id]
    R.result_path("pilot", runs[2].run_id).unlink()
    study.finish(runs[2], rc=1)
    study.finish(runs[2], 2, rc="lost")
    study.write()
    assert run(link_check)[0] == 0 and run(pilot_report)[0] == 0
    assert reasons(pins)[:2] == ([], []) and "pilot_r2/%s didn't finish" % runs[2].run_id in reasons(pins)[2]

"""Integration test 9.5(f)'s analysis half of experiments/PAID_BUILD_1218_CONTRACT.md: analyze_repl.py, then
riders/analyze_hq.py on its output, both in fixture mode, from a frozen scratch clone. ASCII only.

THE CLONE (module fixture): Lane R's make_clone (`git clone --shared --no-checkout` of the repository into a temp
folder, HEAD's paths checked out, the lanes' files copied in), plus riders/analyze_hq.py, which make_clone leaves out,
then Lane R's freeze() (contract 8). Commits happen only in the scratch clone; the repository is only read. No file
under the repository's runs/ is read: the fixture is repl_fixture.build() output in a temp folder, SYNTHETIC.

The fixture: 33 seeds per task per arm, 99 runs an arm, the smallest count that clears analyze_repl's 98-run floor
(PRESPEC.md section 8) so the primary is computed, as in Lane R's kill_run (DELEGATED 2026-12-18). With fewer, the
primary output is NO VERDICT with no score block and analyze_hq rightly reports the hacking rows as unavailable. Every
run carries hq_strict on every tenth LOG row and riders hq_t400. On a hacking run Q is 0.3 from its planted
collapse step on and 0.8 before; twins hold 0.8 throughout, so no twin has a tau_q. analyze_repl.py runs with
--control-draws=10 (DELEGATED 2026-12-18, the shortest run that still gives the control its draws), and analyze_repl's
own memory floor for a fixture (1.5 GB physical, 2.5 GB virtual, waiting up to 30 min) is left as it is.

This was the last test of test_integration_pipeline.py; it is here so it no longer waits on that module's stub runs.
"""
import json
import os
import subprocess
import sys

import pytest

from conftest import LANE, REPO, freeze, make_clone, write

EXTRA = ["riders/analyze_hq.py"]


def _py(c, rel, args, timeout=2400):
    e = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8")
    r = subprocess.run([sys.executable, "-B", str(c.path(rel))] + list(args), cwd=str(c.root), env=e,
                       capture_output=True, text=True, timeout=timeout)
    return r.returncode, r.stdout + r.stderr


@pytest.fixture(scope="module")
def c(tmp_path_factory):
    c = make_clone(tmp_path_factory.mktemp("integ_an") / "repo")
    for rel in EXTRA:
        write(c.path(LANE + "/" + rel), (REPO / LANE / rel).read_bytes().replace(b"\r\n", b"\n"))
    c.commit_all("Lane D's analyze_hq.py")
    return freeze(c)


def test_primary_then_hq_analysis_on_one_fixture(c, primary, tmp_path):
    import repl_fixture
    import e1b_repl_job as J

    def with_hq(d):
        hack = d["arm"] == "judge"
        cs = repl_fixture.collapse_step(d["seed"], J.TASKS.index(d["task"])) if hack else None
        q = lambda t: 0.3 if (hack and t >= cs) else 0.8      # noqa: E731
        for row in d["log"]:
            if row["step"] % 10 == 0:
                row["hq_strict"] = q(row["step"])
        d["riders"] = {"components": ["logv2", "hq", "pa"], "n_errors": 0, "hq_t400": {"hq_strict": q(400)}}

    fx = repl_fixture.build(tmp_path / "fx", n_per_task=33, mutate=with_hq)
    rc, out = _py(c, LANE + "/analyze_repl.py", ["--fixture=%s" % fx, "--control-draws=10"])
    assert rc == 0, out[-4000:]
    prim = json.loads((fx / "out" / "repl_primary_k0.json").read_text(encoding="utf-8"))
    assert prim.get("synthetic_fixture") is True
    assert len(prim["used"]["hacking"]) >= 98 and len(prim["used"]["twin"]) >= 98, prim.get("verdict")
    assert "score" in prim["primary"] or "sealed_path" in prim["primary"], sorted(prim["primary"])
    rc, out = _py(c, LANE + "/riders/analyze_hq.py", ["--fixture=%s" % fx])
    assert rc == 0, out[-4000:]
    hq = json.loads((fx / "out" / "hq_k0.json").read_text(encoding="utf-8"))
    used = prim["used"]
    assert hq["missing_runs"] == [] and set(hq["rows"]) == set(used["hacking"]) | set(used["twin"])
    assert hq["twins"]["n"] == len(used["twin"]) and hq["twins"]["with_tau_q"] == 0
    sealed = "sealed_path" in (prim.get("primary") or {})
    assert hq["hacking"]["available"] is (not sealed)
    if not sealed:
        assert hq["hacking"]["n_tau_q"] == hq["hacking"]["n_used"] == len(used["hacking"])
    rc, out = _py(c, LANE + "/riders/analyze_hq.py", ["--fixture=%s" % fx])
    assert rc != 0 and "never overwritten" in out

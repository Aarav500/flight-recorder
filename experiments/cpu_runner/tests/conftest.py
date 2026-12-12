import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: no __pycache__
"""Shared set-up for the CPU runner tests. Run from the repo root with no AWS credentials:

    env -u AWS_PROFILE AWS_ACCESS_KEY_ID= AWS_SECRET_ACCESS_KEY= AWS_CONFIG_FILE=/nonexistent \\
        AWS_SHARED_CREDENTIALS_FILE=/nonexistent PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1 \\
        python -B -m pytest -q -p no:cacheprovider experiments/cpu_runner/tests

Two guards, both before any test body runs:
  * the session aborts unless AWS_PROFILE is unset, the key variables are empty and both AWS file variables name a
    file that does not exist (Git Bash may rewrite /nonexistent to a Windows path; any missing ".../nonexistent" passes);
  * every way to start a process (subprocess.run, Popen, call, check_call, check_output, os.system) fails the test
    before the process starts, so no real aws, pip, python3 or git can run. The code under test reaches AWS only
    through launch_cpu_aws._run and the instance runner only through injected functions; tests replace both.
"""
import os
import subprocess
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[1]
for _p in (str(HERE), str(ROOT / "experiments" / "fr1_lrspike")):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def _env_problems(env):
    bad = []
    if "AWS_PROFILE" in env:
        bad.append("AWS_PROFILE is set")
    for k in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN"):
        if env.get(k):
            bad.append("%s is not empty" % k)
    for k in ("AWS_CONFIG_FILE", "AWS_SHARED_CREDENTIALS_FILE"):
        v = env.get(k, "")
        if not v.replace("\\", "/").endswith("/nonexistent") or os.path.exists(v):
            bad.append("%s does not name a missing .../nonexistent file" % k)
    return bad


def pytest_configure(config):
    bad = _env_problems(os.environ)
    if bad:
        pytest.exit("REFUSE: run the CPU runner tests with no AWS credentials (%s)" % "; ".join(bad), returncode=3)


@pytest.fixture(autouse=True)
def no_processes(monkeypatch):
    def blocked(*a, **k):
        argv = a[0] if a else k.get("args")
        pytest.fail("a real process was about to start and was blocked: %r" % (argv,))
    for name in ("run", "Popen", "call", "check_call", "check_output"):
        monkeypatch.setattr(subprocess, name, blocked)
    monkeypatch.setattr(os, "system", blocked)
    yield

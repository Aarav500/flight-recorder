"""The user data under a real bash, with J6's stand-ins for every command that would reach AWS, a GPU or the machine's
power (j6_launch/tests/test_j6_userdata.py, which tests the rest of the script). Here: the first command, what happens
when it fails, and one job in each way it can end."""
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

import j6_safety as S
import launch_first8_aws as L
from test_j6_userdata import BASH, OK, STEP, TOOLS, needs_bash, unix

pytestmark = needs_bash
NO_TIMER = '#!/bin/bash\necho "$*" >> "$FAKE_LOG/shutdown"\n[ "$2" != "%s" ]\n'
FAILS = '#!/bin/bash\necho "$*" >> "$FAKE_LOG/shutdown"\nexit 1\n'


@pytest.fixture
def machine(tmp_path, allow_process):
    def run(job, shutdown=None, **over):
        """-> {file name: bytes} in S3 below the job's folder, and what `shutdown` and `poweroff` were called with."""
        s3, log, bin_ = (tmp_path / n for n in ("s3", "log", "bin"))
        for d in (s3, log, bin_):
            d.mkdir()
        tools = dict(TOOLS, poweroff='#!/bin/bash\necho poweroff >> "$FAKE_LOG/shutdown"\n')
        for n, text in dict(tools, **({"shutdown": shutdown} if shutdown else {})).items():
            (bin_ / n).write_bytes(text.encode())
            (bin_ / n).chmod(0o755)
        base = s3 / "e1" / "j6_first8" / "a1" / "first8"
        base.mkdir(parents=True)
        (base / "job.py").write_bytes(job.encode())
        (base / "job.py.lock").write_bytes(b"a lock\n")
        res = tmp_path / "result.json"
        ud = L.user_data(L.lane(), 1, S.sha256(job.encode()), result_path=unix(res), **dict({
            "__WORKDIR__": unix(tmp_path / "work"), "__RETRY_S__": 0, "__TICK_S__": "0.2", "__GRACE_S__": 3,
            "__AGAIN_S__": 1, "__UPLOAD_S__": 2, "__PER_BOOT__": unix(tmp_path / "boot" / "stop.sh")}, **over))
        script = tmp_path / "ud.sh"
        script.write_bytes(('export PATH="%s"\n' % ":".join((unix(bin_), "/usr/bin", "/bin"))).encode() + ud.encode())
        allow_process(Path(BASH).name, "bash")
        subprocess.run([BASH, script.as_posix()], timeout=120, cwd=str(tmp_path), check=False, capture_output=True,
                       stdin=subprocess.DEVNULL, env=dict(
                           os.environ, FAKE_S3=unix(s3), FAKE_LOG=unix(log), RES_PATH=unix(res),
                           REAL_PYTHON=Path(sys.executable).as_posix()))
        power = log / "shutdown"
        return ({p.name: p.read_bytes() for p in base.iterdir()},
                power.read_text().split("\n")[:-1] if power.exists() else [])
    return run


def rc_of(files):
    return S.parse_status(files["status.json"], "first8")["rc"]


def test_the_first_command_and_the_size():
    ud = L.user_data(L.lane(), 1, "0" * 64)
    first = ud.split("\n")[1]
    assert first.startswith("shutdown -h +120 || { shutdown -h now || poweroff; exit 1; } ")
    assert ud.startswith("#!/bin/bash\n") and len(ud.encode("ascii")) < S.USERDATA_MAX
    lane = L.lane()
    plain = S.render(lane, [("a1/first8", 90, "0" * 64)], L.J.UV_VERSION, L.J.UV_WHEEL_SHA256, L.J.RUN_ARGS,
                     "/tmp/result.json")
    assert ud.replace("|| { shutdown -h now || poweroff; exit 1; } ", "", 1) == plain, "all else is J6's"
    assert S.BUCKET in ud and "first8:90:" + "0" * 64 in ud


def test_a_script_of_another_shape_is_refused(monkeypatch):
    monkeypatch.setattr(S, "USER_DATA", S.USER_DATA.replace("#!/bin/bash\n", "#!/bin/bash\nset -u\n", 1))
    with pytest.raises(S.Refused, match="doesn't start with its shutdown timer"):
        L.user_data(L.lane(), 1, "0" * 64)


def test_a_job_that_finishes(machine):
    files, power = machine(STEP.replace("RID", "first8") + OK)
    assert rc_of(files) == 0 and power == ["-h +120", "-h now"]
    listed = S.read_manifest(files["MANIFEST.sha256"])
    assert set(listed) == {"result.json", "job.log"} and all(S.sha256(files[n]) == h for n, h in listed.items())
    assert re.search(r"(?m)^exit \S+Z$", files["boot.log"].decode())


def test_a_job_that_fails_leaves_no_result(machine):
    files, power = machine('echo "Stop: a check"; exit 1\n')
    assert rc_of(files) == 1 and "result.json" not in files and b"Stop: a check" in files["job.log"]
    assert power == ["-h +120", "-h now"]


def test_a_job_that_hangs_is_stopped(machine):
    files, power = machine("sleep 60\n", __STALL_S__=2)
    assert rc_of(files) == "stalled" and "result.json" not in files and power[-1] == "-h now"


def test_no_timer_means_an_immediate_power_off(machine):
    files, power = machine(OK, shutdown=NO_TIMER % "+120")
    assert power == ["-h +120", "-h now"] and set(files) == {"job.py", "job.py.lock"}, "nothing else ran"


def test_and_poweroff_when_shutdown_itself_is_broken(machine):
    files, power = machine(OK, shutdown=FAILS)
    assert power == ["-h +120", "-h now", "poweroff"] and set(files) == {"job.py", "job.py.lock"}

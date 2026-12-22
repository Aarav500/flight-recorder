"""The user data of launch_j6_aws.py under a real bash. Stand-ins for every command that would reach AWS, a GPU or
the machine's power come first on its PATH. The runs end in each way they can, alone and as a host's pair."""
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import j6_safety as S
import j6c_job as J
import launch_j6_aws as L

LOCK = b"a lock\n"
TELL = "7319"                   # in the made-up score and log of a run that finishes
sha = S.sha256


def find_bash():
    p = Path(os.environ.get("ProgramFiles", "")) / "Git" / "bin" / "bash.exe" if os.name == "nt" else Path(
        shutil.which("bash") or "/bin/bash")
    return str(p) if p.is_file() else None


BASH = find_bash()
needs_bash = pytest.mark.skipif(BASH is None, reason="no bash here")
TOOLS = {
    "aws": '''#!/bin/bash
echo "aws $*" >> "$FAKE_LOG/ran"
[ "$1 $2" = "s3 cp" ] || exit 9
at() { case "$1" in s3://*) echo "$FAKE_S3/${1#s3://*/}";; *) echo "$1";; esac; }
S="$(at "$3")"; D="$(at "$4")"
[ -n "${BAD_UP:-}" ] && [ ! -e "$FAKE_LOG/mended" ] && case "$4" in *"$BAD_UP")
  echo x >> "$FAKE_LOG/bad"
  [ "$(wc -l < "$FAKE_LOG/bad")" -lt "${BAD_N:-99}" ] || : > "$FAKE_LOG/mended"
  exit 1;; esac
[ -f "$S" ] || exit 1
mkdir -p "$(dirname "$D")" && cp "$S" "$D" && echo "${4#s3://*/}" >> "$FAKE_LOG/up"
''',
    "shutdown": '#!/bin/bash\necho "$*" >> "$FAKE_LOG/shutdown"\n',
    "nvidia-smi": '#!/bin/bash\necho "$PPID" > "$FAKE_LOG/pid"\necho a made-up GPU\n',
    "apt-get": '#!/bin/bash\necho "apt-get" >> "$FAKE_LOG/ran"\nexit 1\n',
    "timeout": '#!/bin/bash\necho "timeout $1 $2" >> "$FAKE_LOG/ran"\nexec /usr/bin/timeout "$@"\n',
    "python3": '''#!/bin/bash
case "$1 $2" in
  "- "*) exec "$REAL_PYTHON" -E -S "$@";;
  "-m pip") exit "${PIP_RC:-0}";;
  "-m uv") [ "$3" = run ] && { echo "$*" >> "$FAKE_LOG/uv"; exec bash ./job.py; }; echo "uv made up"; exit 0;;
esac
exit 9
'''}
OK = 'echo working; echo "{\\"x\\": 0.7319}" > "$RES_PATH"; exit 0\n'
PARTIAL = 'echo "{\\"partial\\": 1}" > "${RES_PATH%.json}_partial.json"\n'
STEP = 'echo "{\\"run_id\\": \\"RID\\", \\"step\\": 41, \\"rc\\": null, \\"ts\\": \\"x\\"}" > "$E1B_STATUS_PATH"\n'


def unix(p):
    p = Path(p).as_posix()
    return "/%s%s" % (p[0].lower(), p[2:]) if os.name == "nt" else p


class Machine:
    """One instance: the user data of launch_j6_aws.lane() for jobs {folder/run id: a bash script, or None}."""

    def __init__(self, top, allow):
        self.top, self.allow = top, allow

    def run(self, jobs, sums=None, env=None, minutes=None, **over):
        s3, self.log, bin_ = (self.top / n for n in ("s3", "log", "bin"))
        for d in (s3, self.log, bin_):
            d.mkdir()
        for n, text in TOOLS.items():
            (bin_ / n).write_bytes(text.encode())
            (bin_ / n).chmod(0o755)
        self.base, runs = s3 / "e1" / "j6", []
        for key, job in jobs.items():
            (self.base / key).mkdir(parents=True)
            (self.base / key / "job.py.lock").write_bytes(LOCK)
            if job is not None:
                (self.base / key / "job.py").write_bytes(job.encode())
            runs.append((key, (minutes or {}).get(key, 5), (sums or {}).get(key) or sha((job or "").encode())))
        res = self.top / "result.json"
        ud = S.render(L.lane(), [(k, 5, h) for k, _, h in runs], J.UV_VERSION, J.UV_WHEEL_SHA256, J.RUN_ARGS,
                      unix(res), **dict({
                          "__RUNS__": " ".join("%s:%s:%s" % x for x in runs), "__WORKDIR__": unix(self.top / "work"),
                          "__RETRY_S__": 0, "__TICK_S__": "0.2", "__STALL_S__": 60, "__GRACE_S__": 3,
                          "__AGAIN_S__": 1, "__UPLOAD_S__": 2,
                          "__PER_BOOT__": unix(self.top / "boot" / "stop.sh")}, **over))
        script = self.top / "ud.sh"
        script.write_bytes(('export PATH="%s"\n' % ":".join((unix(bin_), "/usr/bin", "/bin"))).encode() + ud.encode())
        self.allow(Path(BASH).name, "bash")
        subprocess.run([BASH, script.as_posix()], timeout=120, cwd=str(self.top), check=False,
                       stdin=subprocess.DEVNULL, capture_output=True, env=dict(
                           os.environ, FAKE_S3=unix(s3), FAKE_LOG=unix(self.log), RES_PATH=unix(res),
                           REAL_PYTHON=Path(sys.executable).as_posix(), **(env or {})))
        return self

    def text(self, name):
        p = self.log / name
        return p.read_text() if p.exists() else ""

    def ended(self, key, rc, *files):
        """The run's files in S3 are these, its final status says rc, and its manifest holds."""
        d, rid = self.base / key, key.split("/")[1]
        st = S.parse_status((d / "status.json").read_bytes(), rid)
        assert st is not None and st["rc"] == rc and st["ts"], (key, st)
        have = {p.name for p in d.iterdir()} - {"job.py", "job.py.lock", "status.json", "boot.log", "MANIFEST.sha256"}
        assert have == set(files), (key, have)
        listed = S.read_manifest(d / "MANIFEST.sha256")
        assert set(files) <= set(listed) and all(L.file_sha(d / n) == listed[n] for n in files)
        boot = (d / "boot.log").read_text()
        assert TELL not in boot
        assert len(re.findall(r"(?m)^%s: end " % rid, boot)) == (0 if rc in ("no-job", "bad-job", "not-run",
                                                                             "boot-failed") else 1)
        a, b, minutes = L.own_minutes(boot.encode(), rid)
        assert (minutes is not None) is ("%s: end rc=%s " % (rid, rc) in boot)
        return st


@pytest.fixture
def machine(tmp_path, allow_process):
    return Machine(tmp_path, allow_process)


def test_userdata_a_run_that_finishes(machine):
    m = machine.run({"pilot/a": STEP.replace("RID", "a") + OK})
    assert m.ended("pilot/a", 0, "result.json", "job.log")["step"] == 41
    assert m.text("shutdown").split("\n") == ["-h +35", "-h now", ""], "the timer first, the power-off last"
    assert (m.top / "boot" / "stop.sh").read_bytes() == b"#!/bin/sh\nshutdown -h now\n"
    assert m.text("uv").split("\n")[0] == "-m " + " ".join(J.RUN_ARGS)
    assert "timeout --kill-after=120 5m\n" in m.text("ran") and "apt-get" not in m.text("ran")
    up = m.text("up").split()
    assert up[-2:] == ["e1/j6/pilot/a/status.json", "e1/j6/pilot/a/boot.log"]
    assert up.index("e1/j6/pilot/a/result.json") < up.index("e1/j6/pilot/a/MANIFEST.sha256") < len(up) - 2


def test_userdata_a_hosts_pair_with_the_rerun_failing(machine):
    """The rerun crashes and leaves a result file. The C run still runs, and never delivers the rerun's file."""
    m = machine.run({"drift/r": OK.replace("exit 0", "exit 3"), "main/c": "exit 4\n"})
    m.ended("drift/r", 3, "result_partial.json", "job.log")
    m.ended("main/c", 4, "job.log")
    assert m.text("shutdown").split("\n") == ["-h +40", "-h now", ""]


@pytest.mark.parametrize("left", [True, False])
def test_userdata_a_crash_with_and_without_a_partial(machine, left):
    m = machine.run({"main/a": (PARTIAL if left else "") + "exit 1\n", "main/b": OK})
    m.ended("main/a", 1, *(["result_partial.json"] if left else []), "job.log")
    m.ended("main/b", 0, "result.json", "job.log")


def test_userdata_a_timer_stop(machine):
    m = machine.run({"main/a": PARTIAL + "sleep 60\n", "main/b": OK}, minutes={"main/a": "0.03"})
    m.ended("main/a", 124, "result_partial.json", "job.log")
    m.ended("main/b", 0, "result.json", "job.log")


def test_userdata_a_stall(machine):
    m = machine.run({"main/a": "sleep 90\n", "main/b": OK}, __STALL_S__=20)      # a busy PC needs seconds to start b
    m.ended("main/a", "stalled", "job.log")
    m.ended("main/b", 0, "result.json", "job.log")


def test_userdata_a_wrong_or_missing_job(machine):
    m = machine.run({"main/a": OK, "main/b": None, "main/c": OK}, sums={"main/a": "0" * 64})
    for key, rc in (("main/a", "bad-job"), ("main/b", "no-job")):
        d = m.base / key
        assert S.parse_status((d / "status.json").read_bytes(), key[5:])["rc"] == rc
        assert not (d / "result.json").exists() and not (d / "job.log").exists()
    m.ended("main/c", 0, "result.json", "job.log")
    assert m.text("uv").count("\n") == 1


def test_userdata_an_upload_that_fails(machine):
    m = machine.run({"main/a": OK}, env={"BAD_UP": "/result.json"}, __UPLOAD_S__=30)
    d = m.base / "main" / "a"
    assert not (d / "result.json").exists() and "upload failed: main/a/result.json" in (d / "boot.log").read_text()
    assert 3 < len(re.findall(r"cp \S+ \S+/result\.json ", m.text("ran"))) < 36, "past three tries, and it gives up"
    assert "result.json" in S.read_manifest(d / "MANIFEST.sha256"), "the manifest says what's missing"
    assert S.parse_status((d / "status.json").read_bytes(), "a")["rc"] == 0


def test_userdata_a_log_gets_three_tries(machine):
    m = machine.run({"main/a": OK}, env={"BAD_UP": "/job.log"})
    assert len(re.findall(r"cp \S+ \S+/job\.log ", m.text("ran"))) == 3
    assert (m.base / "main/a/result.json").is_file()


def test_userdata_an_upload_that_comes_back(machine):
    """m2: S3 fails for more than three tries, and the result still arrives."""
    m = machine.run({"main/a": OK}, env={"BAD_UP": "/result.json", "BAD_N": "5"}, __UPLOAD_S__=60)
    m.ended("main/a", 0, "result.json", "job.log")
    assert len(re.findall(r"cp \S+ \S+/result\.json ", m.text("ran"))) == 6


def test_userdata_a_final_status_is_sent_again(machine):
    """M3: the first run's last status doesn't get through, and the instance sends it again before it powers off."""
    m = machine.run({"main/a": OK, "main/b": 'touch "$FAKE_LOG/mended"\n' + OK}, env={"BAD_UP": "/a/status.json"})
    m.ended("main/a", 0, "result.json", "job.log")
    m.ended("main/b", 0, "result.json", "job.log")
    assert "upload failed: main/a/status.json" in (m.base / "main/a/boot.log").read_text()


def test_userdata_a_signal_after_the_job_has_ended(machine):
    """M3: the machine is told to stop in the seconds between a job's end and the next look at it. Its rc stands."""
    late = '(sleep 1; kill -TERM "$(cat "$FAKE_LOG/pid")") > /dev/null 2>&1 &\n'
    m = machine.run({"main/a": late + OK, "main/b": OK}, __TICK_S__=4)
    m.ended("main/a", 0, "result.json", "job.log")
    assert S.parse_status((m.base / "main/b/status.json").read_bytes(), "b")["rc"] == "not-run"


def test_userdata_a_signal_in_the_middle(machine):
    kill = PARTIAL + 'kill -TERM "$(cat "$FAKE_LOG/pid")"\nsleep 60\n'
    m = machine.run({"main/a": OK, "main/b": kill, "main/c": OK})
    m.ended("main/a", 0, "result.json", "job.log")
    m.ended("main/b", "interrupted", "result_partial.json", "job.log")
    assert S.parse_status((m.base / "main/c/status.json").read_bytes(), "c")["rc"] == "not-run"
    assert m.text("shutdown").endswith("-h now\n") and m.text("uv").count("\n") == 2


def test_userdata_without_uv(machine):
    m = machine.run({"main/a": OK, "main/b": OK}, env={"PIP_RC": "1"})
    for k in "ab":
        assert S.parse_status((m.base / "main" / k / "status.json").read_bytes(), k)["rc"] == "boot-failed"
        assert (m.base / "main" / k / "boot.log").is_file()
    assert m.text("shutdown").endswith("-h now\n") and not m.text("uv") and "apt-get" in m.text("ran")


for _name in [n for n in globals() if n.startswith("test_userdata")]:
    globals()[_name] = needs_bash(globals()[_name])

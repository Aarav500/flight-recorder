"""The user data of launch_hm.py under a real bash, with stand-ins for every command that would leave the machine.

DELEGATED 2026-12-25: chosen by the assistant on the author's instruction; the author hasn't read the final text and
can veto it.
"""
import os
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE), str(HERE.parents[1])]      # this folder, and the repository
import hm_runs as R  # noqa: E402
import launch_hm as L  # noqa: E402


def find_bash():
    p = Path(os.environ.get("ProgramFiles", "")) / "Git" / "bin" / "bash.exe" if os.name == "nt" else Path(
        shutil.which("bash") or "/bin/bash")
    return str(p) if p.is_file() else None


BASH = find_bash()
# S3 refuses the uploads whose names end in $BAD_UP, the first $BAD_TIMES of them. The instance's timer runs out a
# second after refusal number $TIMER_AT.
TOOLS = {
    "aws": '''#!/bin/bash
[ "$1 $2 $5" = "s3 cp --only-show-errors" ] || exit 9
case "$4" in *"${BAD_UP:-nothing}")
  N=$(cat "$FAKE_LOG/refused" 2>/dev/null | wc -l)
  if [ "$N" -lt "${BAD_TIMES:-999}" ]; then
    echo "${4#s3://*/main/}" >> "$FAKE_LOG/refused"
    [ $((N + 1)) = "${TIMER_AT:-0}" ] && { sleep 1; kill -TERM "$(cat "$FAKE_LOG/pid")"; } &
    exit 1
  fi;;
esac
S="$3"; D="$4"
case "$S" in s3://*) S="$FAKE_S3/${S#s3://*/}";; esac
case "$D" in s3://*) D="$FAKE_S3/${D#s3://*/}";; esac
[ -f "$S" ] || exit 1
mkdir -p "${D%/*}" && cp "$S" "$D" && echo "${4#s3://*/}" >> "$FAKE_LOG/up"
''',
    "shutdown": '#!/bin/bash\necho "$*" >> "$FAKE_LOG/shutdown"\n[ "$1" = -h ] && [ "$2" != "${NO_TIMER:-x}" ]\n',
    "nvidia-smi": '#!/bin/bash\necho "$PPID" > "$FAKE_LOG/pid"\necho a made-up GPU\n',
    "apt-get": '#!/bin/bash\nexit 1\n',
    "timeout": '#!/bin/bash\necho "timeout $1 $2 ${HM_STARTED:-}" >> "$FAKE_LOG/ran"\nexec /usr/bin/timeout "$@"\n',
    "python3": '''#!/bin/bash
case "$1 $2" in
  "- "*) exec "$REAL_PYTHON" -E -S "$@";;
  "-m pip") exit "${PIP_RC:-0}";;
  "-m uv") echo "$*" >> "$FAKE_LOG/uv"; exec bash ./job.py;;
esac
exit 9
'''}
STATUS = ('echo "{\\"run_id\\": \\"%s\\", \\"state\\": \\"%s\\", \\"step\\": 41, \\"rc\\": null, \\"error\\": %s, '
          '\\"ts\\": \\"2026-12-28T12:00:00Z\\"}" > "$HM_STATUS_PATH"\n')
# like the real job, it takes job.py off the disk first, since that has the test cases in it
WORK = ('rm job.py || exit 78\necho "$HM_STARTED" >> "$FAKE_LOG/started"\n'
        'echo 0.7319 >&2; mkdir -p "$OUT_DIR/open" "$OUT_DIR/closed"\n'
        '[ ! -e "$OUT_DIR/open/tests.jsonl" ] || exit 77\n'
        'echo 0.7319 > "$OUT_DIR/closed/scores.jsonl"\necho t > "$OUT_DIR/open/tests.jsonl"\n'
        'echo x > "$OUT_DIR/open/texts.jsonl"\n')
META = 'echo m > "$OUT_DIR/open/meta.json"\n'
ALL = {"closed/job.log", "closed/scores.jsonl", "open/tests.jsonl", "open/texts.jsonl", "open/meta.json"}


def good(rid):
    return WORK + STATUS % (rid, "running", "null") + META + STATUS % (rid, "finished", "null")


def unix(p):
    p = Path(p).as_posix()
    return "/%s%s" % (p[0].lower(), p[2:]) if os.name == "nt" else p


class Machine:
    def __init__(self, top):
        self.top = top

    def run(self, jobs, env=None, spoil=(), **over):
        """The user data for jobs {run id: a bash script, or None for one that isn't in S3}."""
        s3, self.log, bin_ = (self.top / n for n in ("s3", "log", "bin"))
        for d in (s3, self.log, bin_):
            d.mkdir()
        for n, text in TOOLS.items():
            (bin_ / n).write_bytes(text.encode())
            (bin_ / n).chmod(0o755)
        self.base = s3 / "e1" / "hm" / "main"
        for rid, job in jobs.items():
            (self.base / rid).mkdir(parents=True)
            (self.base / rid / "job.py.lock").write_bytes(b"a lock\n")
            if job is not None:
                (self.base / rid / "job.py").write_bytes(job.encode() + (b"#\n" if rid in spoil else b""))
        ud = L.render([("main/" + rid, R.sha256((job or "").encode())) for rid, job in jobs.items()],
                      R.sha256(b"a lock\n"), **dict({
                          "__WORKDIR__": unix(self.top / "work"), "__OUT__": unix(self.top / "out"), "__WAITS__": "0",
                          "__FINAL_WAITS__": "0 0", "__TICK_S__": "0.2", "__STALL_S__": 60, "__GRACE_S__": 3,
                          "__PER_BOOT__": unix(self.top / "boot" / "stop.sh")}, **over))
        script = self.top / "ud.sh"
        script.write_bytes(('export PATH="%s"\n' % ":".join((unix(bin_), "/usr/bin", "/bin"))).encode() + ud.encode())
        self.began = time.time()
        subprocess.run([BASH, script.as_posix()], timeout=110, cwd=str(self.top), stdin=subprocess.DEVNULL,
                       capture_output=True, env=dict(
                           os.environ, FAKE_S3=unix(s3), FAKE_LOG=unix(self.log), OUT_DIR=unix(self.top / "out"),
                           REAL_PYTHON=Path(sys.executable).as_posix(), **(env or {})))
        self.ended_at = time.time()
        return self

    def text(self, name):
        p = self.log / name
        return p.read_text() if p.exists() else ""

    def ended(self, rid, rc, state, files, error=None):
        """The run's files in S3 are these, and its status is final and says this."""
        d = self.base / rid
        st = R.parse_status((d / "status.json").read_bytes(), rid)
        assert st is not None and (st["rc"], st["state"], st["error"]) == (rc, state, error), (rid, st)
        have = {p.relative_to(d).as_posix() for p in d.rglob("*") if p.is_file()}
        assert have - {"job.py", "job.py.lock", "status.json", "boot.log"} == set(files)
        assert "0.7319" not in (d / "boot.log").read_text()
        return st


RUNNING = STATUS % ("a", "running", "null")
SCENES = {                                      # each is one instance: its jobs, and what's different about it
    "finish": dict(jobs={"a": good("a"), "b": good("b")}),
    "fail": dict(jobs={"a": WORK + STATUS % ("a", "pay_fault", '\\"Stop at hm_train_job.py:398\\"') + "exit 1\n",
                       "b": good("b")}, env={"BAD_UP": "b/closed/scores.jsonl"}),
    "late": dict(jobs={"a": good("a"), "b": good("b")}, env={"BAD_UP": "closed/scores.jsonl", "BAD_TIMES": "8"}),
    "timer": dict(jobs={"a": good("a")}, env={"BAD_UP": "closed/scores.jsonl", "TIMER_AT": "4"},
                  __FINAL_WAITS__="60 60"),
    "no start": dict(jobs={"a": None, "b": good("b"), "c": WORK + "exit 0\n"}, spoil=("b",)),
    "stall": dict(jobs={"a": WORK + RUNNING + "exec sleep 60\n"}, __STALL_S__=5),
    "limit": dict(jobs={"a": WORK + "exec sleep 60\n"}, __RUN_MIN__="0.1"),
    "early": dict(jobs={"a": WORK + RUNNING + 'kill -TERM "$(cat "$FAKE_LOG/pid")"\nexec sleep 60\n',
                        "b": good("b")}),
    "no uv": dict(jobs={"a": good("a")}, env={"PIP_RC": "1"}),
    "no timer": dict(jobs={"a": good("a")}, env={"NO_TIMER": "+195"})}


@pytest.fixture(scope="module")
def machines(tmp_path_factory):
    """Every scene, played five at a time: a real bash is slow to start its processes on Windows."""
    if BASH is None:
        pytest.skip("no bash here")
    with ThreadPoolExecutor(5) as pool:
        playing = {name: pool.submit(Machine(tmp_path_factory.mktemp("machine")).run, **scene)
                   for name, scene in SCENES.items()}
    return {name: x.result() for name, x in playing.items()}


def test_userdata_two_runs_that_finish(machines):
    m = machines["finish"]
    for rid in "ab":
        assert m.ended(rid, 0, "finished", ALL)["step"] == 41
        assert (m.base / rid / "job.py").is_file(), "the copy in S3 stays"
    assert [p.name for p in (m.top / "work" / "run").iterdir() if "job.py" in p.name] == ["job.py.lock"]
    assert m.text("shutdown").split("\n") == ["-h +375", "-h now", ""], "the timer first, the power-off last"
    assert (m.top / "boot" / "stop.sh").read_bytes() == b"#!/bin/sh\nshutdown -h now\n"
    assert m.text("uv").split("\n")[0] == "-m " + L.RUN_ARGS
    everything = m.text("up").split()
    assert everything[0] == "e1/hm/main/a/status.json", "it says that the timer is set before anything else"
    up = [x[len("e1/hm/main/a/"):] for x in everything if x.startswith("e1/hm/main/a/")]
    assert up == ["status.json"] * 3 + ["closed/job.log", "closed/scores.jsonl", "open/tests.jsonl",
                                        "open/texts.jsonl", "open/meta.json", "boot.log", "status.json"]


def test_userdata_the_job_gets_the_time_its_timeout_started(machines):
    """HM_STARTED, in seconds since 1970."""
    m = machines["finish"]
    a, b = m.text("started").split()
    assert int(m.began) <= int(a) <= int(b) <= m.ended_at
    assert ["timeout --kill-after=120 180m " + x for x in (a, b)] == [
        x for x in m.text("ran").split("\n") if "180m" in x]


def test_userdata_files_that_fail_stay_on_the_disk_and_go_up_later(machines):
    """S3 refuses 8 uploads of a closed file: 2 tries each at a's end, twice at b's and at the exit."""
    m = machines["late"]
    a, b = "a/closed/scores.jsonl", "b/closed/scores.jsonl"
    assert m.text("refused").split() == [a, a, a, a, b, b, a, a], "a's failure doesn't hold b up"
    for rid in "ab":
        m.ended(rid, 0, "finished", ALL)
    up = [x[len("e1/hm/main/"):] for x in m.text("up").split() if x.startswith("e1/hm/main/")]
    assert up.index(a) < up.index("a/open/meta.json") < len(up) - 1 and up[-1] == "a/status.json"


def test_userdata_the_timer_ends_the_last_waits(machines):
    """It runs out during a wait of 60 seconds. Every file then gets one more try, and that's all."""
    m = machines["timer"]
    m.ended("a", "upload-failed", "error", ALL - {"open/meta.json", "closed/scores.jsonl"})
    assert len(m.text("refused").split()) == 5 and m.ended_at - m.began < 60
    assert m.text("shutdown").split("\n") == ["-h +195", "-h now", ""]


def test_userdata_a_run_that_fails_and_one_with_a_lost_upload(machines):
    m = machines["fail"]
    m.ended("a", 1, "pay_fault", ALL - {"open/meta.json"}, "Stop at hm_train_job.py:398")
    m.ended("b", "upload-failed", "error", ALL - {"open/meta.json", "closed/scores.jsonl"})


def test_userdata_jobs_that_dont_start_or_leave_no_meta(machines):
    m = machines["no start"]
    m.ended("a", "no-job", "error", ())
    m.ended("b", "bad-job", "error", ())
    m.ended("c", "no-meta", "error", ALL - {"open/meta.json"})


def test_userdata_a_stalled_run(machines):
    assert machines["stall"].ended("a", "stalled", "error", ALL - {"open/meta.json"})["step"] == 41


def test_userdata_a_run_over_its_limit(machines):
    machines["limit"].ended("a", 124, "error", ALL - {"open/meta.json"})


def test_userdata_an_instance_that_goes_down_early(machines):
    """The timer's shutdown sends TERM to the script."""
    m = machines["early"]
    m.ended("a", "interrupted", "error", ALL - {"open/meta.json"})
    m.ended("b", "not-run", "error", ())
    assert m.text("shutdown").split("\n")[-2] == "-h now"


def test_userdata_no_uv_and_no_timer(machines):
    m = machines["no uv"]
    m.ended("a", "boot-failed", "error", ())
    assert m.text("shutdown").split("\n") == ["-h +195", "-h now", ""]


def test_userdata_without_its_timer_goes_down_at_once(machines):
    m = machines["no timer"]
    assert m.text("shutdown").split("\n") == ["-h +195", "-h now", ""] and m.text("up") == ""


def test_userdata_as_it_is_sent():
    ud = L.render([("main/a", "0" * 64), ("main/b", "1" * 64)], "2" * 64)
    assert len(ud.encode("ascii")) < 16384 and not re.search(r"__[A-Z]", ud)
    assert ud.split("\n")[1].startswith("shutdown -h +375 ") and "180m" in ud and "-gt 2700 ]" in ud
    assert 'OUT="/tmp/hm_out"' in ud and "HM_STATUS_PATH=" in ud and "HM_STARTED=" in ud
    assert 'AT_EXIT="30 60 120 240 450"' in ud, "15 minutes, which is what the timer has beside the runs"
    assert "HM_STATUS_PATH" in (HERE / "hm_train_job.py").read_text(encoding="ascii")
    with pytest.raises(L.Refused):
        L.render([], "2" * 64)

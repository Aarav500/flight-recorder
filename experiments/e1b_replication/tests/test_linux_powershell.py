"""tests/linux_powershell.py: the free-memory answer on a machine without PowerShell. ASCII only."""
import re
import subprocess
import sys

import conftest as CF
import pytest

MEMINFO = ("MemTotal:       16000000 kB\nMemFree:          900000 kB\nMemAvailable:    5000000 kB\n"
           "SwapFree:         250000 kB\n")


def the_question():
    """The words the registered gate sends, read from the gate itself, so a changed question fails here."""
    src = (CF.REPO / CF.LANE / "riders/neutrality_gate.py").read_text(encoding="ascii")
    body = src.split("def free_memory_kb():", 1)[1].split("try:", 1)[0]
    return eval(re.search(r"cmd = (\[.*?\])\n", body, re.S).group(1))


def test_it_answers_the_gates_question_with_available_memory():
    import linux_powershell as LP
    q = the_question()
    assert q[0] == "powershell" and LP.answer(q[1:], MEMINFO) == "5000000 5250000"


@pytest.mark.parametrize("args", [[], ["-NoProfile", "-Command", "Get-Date"], ["-Command", "FreePhysicalMemory"]])
def test_it_answers_nothing_else(args):
    import linux_powershell as LP
    assert LP.answer(args, MEMINFO) is None


def test_as_a_program_it_fails_on_another_question():
    r = subprocess.run([sys.executable, "-B", str(CF.HERE / "linux_powershell.py"), "-NoProfile", "-Command",
                        "Get-Date"],
                       capture_output=True, text=True)
    assert r.returncode == 1 and r.stdout == ""


def test_it_goes_on_path_only_where_powershell_is_missing(tmp_path):
    env = {"PATH": "somewhere"}
    CF.add_linux_powershell(tmp_path / "a", env, posix=True, found="/usr/bin/pwsh-already-there")
    CF.add_linux_powershell(tmp_path / "b", env, posix=False, found=None)
    assert env == {"PATH": "somewhere"} and not (tmp_path / "a").exists() and not (tmp_path / "b").exists()
    CF.add_linux_powershell(tmp_path / "c", env, posix=True, found=None)
    assert env["PATH"].startswith(str(tmp_path / "c")) and env["PATH"].endswith("somewhere")
    text = (tmp_path / "c" / "powershell").read_bytes()
    assert text.startswith(b"#!/bin/sh\n") and b"\r" not in text and b"linux_powershell.py" in text

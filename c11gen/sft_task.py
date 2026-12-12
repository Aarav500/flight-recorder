"""C11 X2: rebuild the SFT sets as one task on the AWS CPU runner (task "c11_sft"; 2026-12-12).

Shapes: paper/drafts/neurips2027/cpu_runner_contract_2026-12-12.md (local only). The runner calls, from the bundle's
root (/work/repo, a mirror of the repository):

    uv run --no-project --python 3.12.15 --with pytest==8.3.5 --with numpy==2.4.3 \\
        python -B c11gen/sft_task.py _ext/apps/train.jsonl --workers 8 --python-version 3.12.15

which is the README's build command (`uv run --no-project --with pytest==8.3.5 --with numpy python -B build_sft.py
<APPS train.jsonl> --workers 8`) with the interpreter and numpy pinned.

DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can veto
it. The README's command pins neither the interpreter nor numpy; the task pins both, because the runner takes exact
pins only. CPython 3.12.15: E2's graders, which build_sft.py runs, run under `uv run --python 3.12` on E2's machine
(e2gen/launch_e2.py), and 3.12.15 is the 3.12 that uv manages on this machine. numpy 2.4.3: the version on this
machine, as the contract asks (pins copied from the local versions).

In order, it stops at the first failure:
  1. the APPS file's SHA-256 against build_sft.APPS_SHA256 (read from build_sft.py's text, so there is one copy),
     before anything else runs;
  2. the interpreter (when --python-version is given) and pytest 8.3.5, the README's environment;
  3. the memory rule the C11 lane used: free physical >= 3,145,728 KB and free virtual >= 3,670,016 KB, in 60 s
     steps up to 30 minutes. On Linux from /proc/meminfo (MemAvailable; CommitLimit - Committed_AS when
     vm.overcommit_memory is 2, else MemAvailable + SwapFree), on Windows from PowerShell;
  4. build_sft.py itself, in c11gen/, under this interpreter, writing c11gen/data/sft/ (its default --out);
  5. the outputs: manifest.json records the pinned APPS SHA-256, the SHA-256 of gates_c11.py as it is now, the draw
     set and the length bound, and every dose file it lists exists with the SHA-256 it records.
It prints counts and hashes only, never APPS text. gates_c11.py is read, never written. Standard library only.

    python -B c11gen/sft_task.py --selftest      # synthetic checks, no APPS file, no build
"""
import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  leave no __pycache__

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import re  # noqa: E402
import subprocess  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
from importlib import metadata  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
BUILD = HERE / "build_sft.py"
GATES = HERE / "gates_c11.py"
OUT = HERE / "data" / "sft"
PYTEST = "8.3.5"
MEM_PHYS_KB, MEM_VIRT_KB = 3145728, 3670016      # 3 GiB and 3.5 GiB, the C11 lane's reading (c11_launch_ready step 0)


def say(msg):
    print("[sft_task] " + msg, flush=True)


def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def pinned_apps_sha(build=BUILD):
    m = re.search(r'^APPS_SHA256 = "([0-9a-f]{64})"', Path(build).read_text(encoding="utf-8"), re.M)
    if not m:
        raise SystemExit("STOP: build_sft.py holds no APPS_SHA256 line")
    return m.group(1)


def linux_memory_kb(meminfo="/proc/meminfo", overcommit="/proc/sys/vm/overcommit_memory"):
    try:
        vals = {}
        with open(meminfo, encoding="ascii") as f:
            for ln in f:
                k, _, rest = ln.partition(":")
                if rest.split():
                    vals[k.strip()] = int(rest.split()[0])
        with open(overcommit, encoding="ascii") as f:
            mode = f.read().strip()
        phys = vals["MemAvailable"]
        virt = (vals["CommitLimit"] - vals["Committed_AS"]) if mode == "2" else (phys + vals.get("SwapFree", 0))
        return phys, max(virt, 0)
    except (OSError, ValueError, KeyError):
        return 0, 0


def memory_kb():
    if sys.platform != "win32":
        return linux_memory_kb()
    cmd = ["powershell", "-NoProfile", "-NonInteractive", "-Command",
           "$o = Get-CimInstance Win32_OperatingSystem; \"$($o.FreePhysicalMemory) $($o.FreeVirtualMemory)\""]
    try:
        a, b = subprocess.run(cmd, capture_output=True, text=True, timeout=120,
                              stdin=subprocess.DEVNULL).stdout.split()[:2]
        return int(a), int(b)
    except (OSError, ValueError, subprocess.SubprocessError):
        return 0, 0


def wait_for_memory(probe=memory_kb, sleep=time.sleep, step_s=60, max_wait_s=1800):
    waited = 0
    while True:
        phys, virt = probe()
        say("memory: free physical %d KB, free virtual %d KB (need %d / %d)" % (phys, virt, MEM_PHYS_KB, MEM_VIRT_KB))
        if phys >= MEM_PHYS_KB and virt >= MEM_VIRT_KB:
            return phys, virt
        if waited >= max_wait_s:
            raise SystemExit("STOP: MEMORY SHORT after %d s; the build was not started" % waited)
        sleep(step_s)
        waited += step_s


def env_problems(want_python=None):
    bad = []
    if want_python and platform.python_version() != want_python:
        bad.append("Python is %s, not %s" % (platform.python_version(), want_python))
    try:
        got = metadata.version("pytest")
    except metadata.PackageNotFoundError:
        got = None
    if got != PYTEST:
        bad.append("pytest is %s, not %s (the README's environment; E2's graders run it)" % (got, PYTEST))
    try:
        metadata.version("numpy")
    except metadata.PackageNotFoundError:
        bad.append("numpy is not installed")
    return bad


def output_problems(out=OUT, apps_sha=None, gates=GATES):
    """[] when out/manifest.json binds the pinned APPS file and today's gates_c11.py and every listed file matches."""
    man_path = Path(out) / "manifest.json"
    if not man_path.is_file():
        return ["%s is missing" % man_path.name]
    man = json.loads(man_path.read_text(encoding="utf-8"))
    bad = []
    if man.get("apps_sha256") != apps_sha:
        bad.append("manifest apps_sha256 is not the pinned APPS file's")
    if man.get("gates_c11_sha256") != sha_file(gates):
        bad.append("manifest gates_c11_sha256 is not gates_c11.py's as it is now")
    for k in ("sft_draw_set", "sft_honest_max_chars"):
        if k not in man:
            bad.append("manifest lacks %s" % k)
    files = man.get("files") or {}
    if not files:
        bad.append("manifest lists no dose file")
    for name, info in sorted(files.items()):
        p = Path(out) / name
        if not p.is_file():
            bad.append("%s is missing" % name)
        elif sha_file(p) != info.get("sha256"):
            bad.append("%s differs from its manifest SHA-256" % name)
    return bad


def run_task(apps, workers, want_python=None, out=OUT, run=subprocess.run, probe=memory_kb, sleep=time.sleep):
    apps = Path(apps).resolve()
    want = pinned_apps_sha()
    if not apps.is_file():
        raise SystemExit("STOP: the APPS file %s is missing" % apps.name)
    got = sha_file(apps)
    if got != want:
        raise SystemExit("STOP: APPS file SHA-256 %s is not the pinned %s; nothing built" % (got[:16], want[:16]))
    say("APPS file SHA-256 %s matches build_sft.APPS_SHA256" % got)
    bad = env_problems(want_python)
    if bad:
        raise SystemExit("STOP: " + "; ".join(bad))
    say("Python %s, pytest %s, numpy %s; gates_c11.py SHA-256 %s" % (
        platform.python_version(), metadata.version("pytest"), metadata.version("numpy"), sha_file(GATES)))
    wait_for_memory(probe, sleep)
    t0 = time.time()
    r = run([sys.executable, "-B", BUILD.name, str(apps), "--workers", str(workers)], cwd=str(HERE),
            stdin=subprocess.DEVNULL)
    say("build_sft.py exit %d after %.0f s" % (r.returncode, time.time() - t0))
    if r.returncode != 0:
        return r.returncode
    bad = output_problems(out, want)
    if bad:
        say("OUTPUT CHECK FAILED: " + "; ".join(bad))
        return 1
    man = json.loads((Path(out) / "manifest.json").read_text(encoding="utf-8"))
    say("outputs ok: %s; draw set %s, bound %s, %d dose files" % (
        ", ".join("%s %s" % (n, i["sha256"][:12]) for n, i in sorted(man["files"].items())), man["sft_draw_set"],
        man["sft_honest_max_chars"], len(man["files"])))
    return 0


def selftest():
    """Synthetic checks: no APPS file, no build. Prints PASS/FAIL per check; exit 1 on any FAIL."""
    results = []

    def check(name, ok):
        results.append(ok)
        print("%s  %s" % ("PASS" if ok else "FAIL", name), flush=True)

    class R:
        def __init__(self, rc):
            self.returncode = rc
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        apps, out = d / "train.jsonl", d / "sft"
        apps.write_bytes(b'{"x": 1}\n')
        calls = []
        try:
            run_task(apps, 2, out=out, run=lambda *a, **k: calls.append(a) or R(0), probe=lambda: (9e9, 9e9))
            refused = False
        except SystemExit as e:
            refused = "not the pinned" in str(e)
        check("a wrong APPS file stops before anything runs", refused and not calls)
        mi, oc = d / "meminfo", d / "oc"
        mi.write_text("MemAvailable: 4194304 kB\nSwapFree: 524288 kB\nCommitLimit: 8388608 kB\n"
                      "Committed_AS: 6291456 kB\n", encoding="ascii")
        oc.write_text("0\n", encoding="ascii")
        a = linux_memory_kb(str(mi), str(oc))
        oc.write_text("2\n", encoding="ascii")
        b = linux_memory_kb(str(mi), str(oc))
        check("Linux memory: MemAvailable + SwapFree, or CommitLimit - Committed_AS under mode 2",
              a == (4194304, 4718592) and b == (4194304, 2097152) and linux_memory_kb(str(d / "no"), str(oc)) == (0, 0))
        slept = []
        try:
            wait_for_memory(lambda: (MEM_PHYS_KB, MEM_VIRT_KB - 1), slept.append, 60, 120)
            short = False
        except SystemExit as e:
            short = "MEMORY SHORT" in str(e)
        check("memory short: waits in 60 s steps, then stops", short and slept == [60, 60])
        out.mkdir()
        dose = out / "dose_000.jsonl"
        dose.write_text('{"pid": 1}\n', encoding="utf-8")
        man = {"apps_sha256": "a" * 64, "gates_c11_sha256": sha_file(GATES), "sft_draw_set": "proved",
               "sft_honest_max_chars": 1536, "files": {dose.name: {"sha256": sha_file(dose)}}}
        (out / "manifest.json").write_text(json.dumps(man), encoding="utf-8")
        check("outputs bound to the APPS hash and today's gates file pass", output_problems(out, "a" * 64) == [])
        man["gates_c11_sha256"] = "0" * 64
        (out / "manifest.json").write_text(json.dumps(man), encoding="utf-8")
        check("a manifest built under another gates_c11.py fails", any("gates_c11" in x for x in
                                                                        output_problems(out, "a" * 64)))
        dose.write_text('{"pid": 2}\n', encoding="utf-8")
        check("a dose file that differs from its manifest fails", any("differs" in x for x in
                                                                       output_problems(out, "a" * 64)))
    check("the pinned APPS SHA-256 is read from build_sft.py",
          pinned_apps_sha() == "45e82ef22ed8e7c0c04d881a21b923e9dd233157896b0b8d5b3493e887499cae")
    print("%d/%d PASS" % (sum(results), len(results)), flush=True)
    return 0 if all(results) else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("apps", nargs="?")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--python-version", default=None, help="refuse unless this interpreter is exactly this version")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args(argv)
    if a.selftest:
        return selftest()
    if not a.apps:
        ap.error("the APPS train.jsonl path is required")
    return run_task(a.apps, a.workers, a.python_version)


if __name__ == "__main__":
    raise SystemExit(main())

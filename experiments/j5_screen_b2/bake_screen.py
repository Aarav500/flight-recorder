"""J5 SCREEN BAKE, ROUTE A, BATCH 2. Builds job files only: nothing here launches, uploads or spends. ASCII only.
It's batch 1's frozen experiments/j5_screen/bake_screen.py with the lines diffcheck.py lists changed.

WHAT IT BUILDS
  <out_dir>/<run_id>/job.py and job.py.lock for the J5 screen, from a named commit, the way scripts/e1b_job.py's
  bake() builds an E1b job (scripts/e1b_job.py:489-551). job.py is:
    * E1b's PEP 723 header, byte for byte, cut from E1b's registered template (scripts/e1b_job.py at
      E1B_PACKAGE_COMMIT, SHA-256 E1B_TEMPLATE_SHA256), so E1b's lock fits and no new package is installed;
    * then experiments/j5_screen_b2/screen_job.py at the commit, with its placeholders filled.
  ROUTE A (FR's notes, R14 Q1): E1b's package bytes are unchanged. The package is git archive of flightrecorder/ at
  E1B_PACKAGE_COMMIT, whose tree is E1B_PACKAGE_TREE, never the commit being baked. J5's tasks travel as a second
  blob: experiments/j5_task_pool_b2/j5_tasks_b2.py at the commit, which must have the SHA-256 screen_job.py pins as
  POOL_SHA256, the pin's only place in the code. The job checks the pool's hash first, then the package, the lock and
  the gate (screen_job.py, "ORDER OF CHECKS").

CHECKS (each refusal raises before anything is written)
  * the commit resolves; the working-tree screen_job.py equals its blob there (LF);
  * every blob read is LF (no CRLF), so each SHA-256 is of LF text;
  * E1b's template at E1B_PACKAGE_COMMIT has E1B_TEMPLATE_SHA256; the lock at the commit has E1B_LOCK_SHA256;
  * flightrecorder/ at E1B_PACKAGE_COMMIT is tree E1B_PACKAGE_TREE, holds E1b's required files, and its
    twin_gate.py has E1B_GATE_SHA256;
  * screen_job.py at the commit pins POOL_SHA256 once, so not while it's UNSET, and the pool has that SHA-256 at the
    commit and at HEAD;
  * every placeholder appears exactly once in the template, none is left after substitution, and job.py
    compiles.

    python experiments/j5_screen_b2/bake_screen.py --bake STAGE COMMIT OUT_DIR    # bake, print provenance
"""
from __future__ import annotations

import base64
import gzip
import hashlib
import io
import json
import py_compile
import re
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

TEMPLATE_PATH = "experiments/j5_screen_b2/screen_job.py"
POOL_PATH = "experiments/j5_task_pool_b2/j5_tasks_b2.py"
LOCK_PATH = "experiments/e1b_uv.lock"
GATE_PATH = "flightrecorder/repro/twin_gate.py"
PACKAGE_DIR = "flightrecorder"
# E1b's registered values (experiments/e1b_pins.json _registered; experiments/e1b_preregistration.md sections 13
# and 14). E1B_PACKAGE_COMMIT is the commit E1b's main stage launched from; its flightrecorder/ is E1B_PACKAGE_TREE.
E1B_PACKAGE_COMMIT = "6b73e22cf9fa00f94d3e33f8f45b228a5dc04f4b"
E1B_PACKAGE_TREE = "d2a1299f7732aaff6e27b28a0fe8c3d9d966b2be"
E1B_TEMPLATE_PATH = "scripts/e1b_job.py"
E1B_TEMPLATE_SHA256 = "b8fd924529c1301772cb3c677be2dfd8e9db73383296878a83f76c16ba6222d3"
E1B_GATE_SHA256 = "300d60a31397f36dbdc8f8f3530c044204e00fe0d57344826379ce26906299ad"
E1B_LOCK_SHA256 = "29b5b20ba5c257d90b841d8917eaa26c9cbb892963aa035b9e6576f86311f77e"
STAGES = ("screen_b2",)
UV_VERSION = "0.12.23"
UV_WHEEL_SHA256 = "565c6e2874dbeae86c02f3dea97255e878fec672659a73d4930c6b93fcab2fff"   # scripts/e1b_job.py:145
PYTHON_VERSION = "3.12.15"
RUN_ARGS = ["uv", "run", "--no-config", "--locked", "--python", PYTHON_VERSION, "--managed-python", "job.py"]
REQUIRED = ("flightrecorder/__init__.py", "flightrecorder/repro/__init__.py", GATE_PATH,
            "flightrecorder/repro/reward_judge.py", "flightrecorder/repro/reward_testhack.py",
            "flightrecorder/repro/reward_codeset.py", "flightrecorder/repro/oracle_lenient.py")
PLACEHOLDERS = ("__RUN_ID__", "__STAGE__", "__GIT_COMMIT__", "__PACKAGE_SHA256__", "__LOCK_SHA256__",
                "__GATE_SHA256__", "__TEMPLATE_SHA256__", "__PKG_B64__", "__POOL_B64__")


def run_id(stage):
    return "j5screen_%s" % stage


def sha256(b):
    return hashlib.sha256(b).hexdigest()


def _git(*args):
    r = subprocess.run(["git", "--no-optional-locks", "-C", str(ROOT), *args], capture_output=True)
    if r.returncode != 0:
        raise RuntimeError("git %s failed: %s" % (" ".join(args), r.stderr.decode("utf-8", "replace").strip()[-600:]))
    return r.stdout


def blob(commit, path):
    """The committed bytes of path, refusing CRLF so every SHA-256 is of LF text."""
    data = _git("cat-file", "blob", "%s:%s" % (commit, path))
    if b"\r\n" in data:
        raise RuntimeError("%s at %s has CRLF line endings" % (path, commit[:12]))
    return data


def package_tar(commit):
    """git archive of flightrecorder/ at commit, with E1b's -c settings (scripts/e1b_job.py:482-486)."""
    return _git("-c", "core.autocrlf=false", "-c", "core.eol=lf", "-c", "tar.umask=0002",
                "archive", "--format=tar", commit, PACKAGE_DIR + "/")


def e1b_header(e1b_template):
    """E1b's PEP 723 block: the start of its UV string through the closing '# ///' line, newline included."""
    text = e1b_template.decode("ascii")
    m = re.search(r"^UV = r'''(# /// script\n.*?\n# ///\n)", text, re.S | re.M)
    if not m:
        raise RuntimeError("no PEP 723 block found at the start of E1b's UV string")
    return m.group(1)


def pinned_pool_sha(template):
    found = re.findall(r'^POOL_SHA256 = "([0-9a-f]{64})"$', template.decode("ascii"), re.M)
    if len(found) != 1:
        raise RuntimeError("the template pins POOL_SHA256 %d times, not once. It's UNSET until the pool is committed"
                           % len(found))
    return found[0]


def check_package(tar, gate_src=None):
    with tarfile.open(fileobj=io.BytesIO(tar), mode="r:") as t:
        names = set(t.getnames())
        missing = [p for p in REQUIRED if p not in names]
        if missing:
            raise RuntimeError("the package lacks %s" % ", ".join(missing))
        gate = t.extractfile(GATE_PATH).read()
    if sha256(gate) != E1B_GATE_SHA256:
        raise RuntimeError("the archived twin_gate.py is not E1b's")
    if gate_src is not None and gate != gate_src:
        raise RuntimeError("the archived twin_gate.py differs from its blob")


def render(header, template, subs):
    """Pure: header + template with each placeholder replaced. No git and no file read."""
    if not header.startswith("# /// script\n") or not header.endswith("# ///\n"):
        raise RuntimeError("the header is not a PEP 723 block")
    if template.startswith("# /// script"):
        raise RuntimeError("the template already carries a PEP 723 block")
    if set(subs) != set(PLACEHOLDERS):
        raise RuntimeError("substitutions %s are not the placeholders %s" % (sorted(subs), sorted(PLACEHOLDERS)))
    for k in PLACEHOLDERS:
        if template.count(k) != 1:
            raise RuntimeError("placeholder %s appears %d times in the template" % (k, template.count(k)))
    src = template
    for k in PLACEHOLDERS:
        src = src.replace(k, str(subs[k]))
    rest = src.replace(str(subs["__PKG_B64__"]), "").replace(str(subs["__POOL_B64__"]), "")
    left = re.findall(r"__[A-Z][A-Z0-9_]*__", rest)
    if left:
        raise RuntimeError("unsubstituted placeholders: " + ", ".join(sorted(set(left))))
    out = header + src
    out.encode("ascii")
    return out


def b64gz(data):
    return base64.b64encode(gzip.compress(data, compresslevel=9, mtime=0)).decode("ascii")


def bake(stage, commit, out_dir):
    """Write <out_dir>/<run_id>/job.py and job.py.lock from commit. Returns (job_path, provenance)."""
    if stage not in STAGES:
        raise ValueError("stage %r is not one of %s" % (stage, ", ".join(STAGES)))
    sha = _git("rev-parse", "--verify", "%s^{commit}" % commit).decode().strip()
    if not re.fullmatch(r"[0-9a-f]{40}", sha):
        raise RuntimeError("commit %r did not resolve to a full sha: %r" % (commit, sha))
    template = blob(sha, TEMPLATE_PATH)
    here = (ROOT / TEMPLATE_PATH).read_bytes().replace(b"\r\n", b"\n")
    if here != template:
        raise RuntimeError("%s differs from its committed version at %s" % (TEMPLATE_PATH, sha[:12]))
    pin = pinned_pool_sha(template)                    # refused here while it's unset
    e1b_template = blob(E1B_PACKAGE_COMMIT, E1B_TEMPLATE_PATH)
    if sha256(e1b_template) != E1B_TEMPLATE_SHA256:
        raise RuntimeError("E1b's template at its package commit is not the registered one")
    lock = blob(sha, LOCK_PATH)
    if sha256(lock) != E1B_LOCK_SHA256:
        raise RuntimeError("%s at %s is not E1b's lock" % (LOCK_PATH, sha[:12]))
    tree = _git("rev-parse", "%s:%s" % (E1B_PACKAGE_COMMIT, PACKAGE_DIR)).decode().strip()
    if tree != E1B_PACKAGE_TREE:
        raise RuntimeError("flightrecorder/ at E1b's package commit is tree %s, not %s" % (tree, E1B_PACKAGE_TREE))
    tar = package_tar(E1B_PACKAGE_COMMIT)
    check_package(tar, blob(E1B_PACKAGE_COMMIT, GATE_PATH))
    for rev in (sha, "HEAD"):
        pool = blob(rev, POOL_PATH)
        if sha256(pool) != pin:
            raise RuntimeError("the pool at %s has SHA-256 %s, not the template's pin %s"
                               % (rev[:12], sha256(pool), pin))
    rid = run_id(stage)
    prov = {"run_id": rid, "stage": stage, "git_commit": sha, "package_commit": E1B_PACKAGE_COMMIT,
            "package_sha256": sha256(tar), "template_sha256": sha256(template), "lock_sha256": sha256(lock),
            "gate_sha256": E1B_GATE_SHA256, "pool_sha256": sha256(pool)}
    subs = {"__RUN_ID__": rid, "__STAGE__": stage, "__GIT_COMMIT__": sha,
            "__PACKAGE_SHA256__": prov["package_sha256"], "__LOCK_SHA256__": prov["lock_sha256"],
            "__GATE_SHA256__": prov["gate_sha256"], "__TEMPLATE_SHA256__": prov["template_sha256"],
            "__PKG_B64__": b64gz(tar), "__POOL_B64__": b64gz(pool)}
    src = render(e1b_header(e1b_template), template.decode("ascii"), subs)
    job_dir = Path(out_dir) / rid
    job_dir.mkdir(parents=True, exist_ok=True)
    job_path = job_dir / "job.py"
    job_path.write_bytes(src.encode("ascii"))
    (job_dir / "job.py.lock").write_bytes(lock)
    with tempfile.TemporaryDirectory() as d:
        py_compile.compile(str(job_path), cfile=str(Path(d) / "job.pyc"), doraise=True)
    prov["job_sha256"] = sha256(job_path.read_bytes())
    return job_path, prov


def main(argv):
    if len(argv) == 4 and argv[0] == "--bake":
        _, prov = bake(argv[1], argv[2], argv[3])
        print(json.dumps(prov, indent=1, sort_keys=True))
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    sys.exit(main(sys.argv[1:]))

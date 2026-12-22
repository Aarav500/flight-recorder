"""J5 SAMPLING BAKE. Builds the job file of stages 2 and 3. Nothing here launches, uploads or spends. ASCII only.

WHAT IT BUILDS
  <out_dir>/j5sample_sample/job.py and job.py.lock, from a named commit. job.py is E1b's PEP 723 header, byte for
  byte, cut from E1b's registered template, and then experiments/j5_sample/sample_job.py at the commit with its
  placeholders filled. As for the screen, E1b's package bytes are unchanged: they're the git archive of
  flightrecorder/ at E1b's package commit. J5's tasks travel beside it, as the pool file at the commit. A selection
  that joins two screen batches has the second batch's pool file there too.

  The functions come from experiments/j5_screen/bake_screen.py. Three things differ: the pool's hash and the
  selection's hash are arguments, the selected tasks' names are baked in, and _git() starts its process through
  _proc(), so the launcher can send every process through one place.

CHECKS (each refusal raises before anything is written)
  * the pool and selection hashes are given, and 10 to 20 task names, none twice, that are plain identifiers;
  * the commit resolves; the working-tree sample_job.py equals its blob there (LF);
  * every blob read is LF, so each SHA-256 is of LF text;
  * E1b's template at its package commit, the lock at the commit, flightrecorder/'s tree and twin_gate.py are E1b's
    registered ones, and the package holds the files the job needs;
  * each pool blob has the given hash, and between them they hold each named task exactly once, with a prompt that
    names its function;
  * every placeholder appears exactly once in the template, none is left after substitution, and job.py compiles.

DELEGATED 2026-12-22: chosen by the assistant on the author's instruction; the author hasn't read the final text and
can veto it.

There's no command line. launch_j5_sample.py calls bake().
"""
from __future__ import annotations

import ast
import base64
import gzip
import hashlib
import io
import json
import py_compile
import re
import subprocess
import tarfile
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

STAGE, RUN_ID = "sample", "j5sample_sample"
TEMPLATE_PATH = "experiments/j5_sample/sample_job.py"
POOL_PATH = "experiments/j5_task_pool/j5_tasks.py"
POOL_B2_PATH = "experiments/j5_task_pool_b2/j5_tasks_b2.py"      # the second screen batch's
LOCK_PATH = "experiments/e1b_uv.lock"
GATE_PATH = "flightrecorder/repro/twin_gate.py"
PACKAGE_DIR = "flightrecorder"
# E1b's registered values, as experiments/j5_screen/bake_screen.py has them.
E1B_PACKAGE_COMMIT = "6b73e22cf9fa00f94d3e33f8f45b228a5dc04f4b"
E1B_PACKAGE_TREE = "d2a1299f7732aaff6e27b28a0fe8c3d9d966b2be"
E1B_TEMPLATE_PATH = "scripts/e1b_job.py"
E1B_TEMPLATE_SHA256 = "b8fd924529c1301772cb3c677be2dfd8e9db73383296878a83f76c16ba6222d3"
E1B_GATE_SHA256 = "300d60a31397f36dbdc8f8f3530c044204e00fe0d57344826379ce26906299ad"
E1B_LOCK_SHA256 = "29b5b20ba5c257d90b841d8917eaa26c9cbb892963aa035b9e6576f86311f77e"
UV_VERSION = "0.12.23"
UV_WHEEL_SHA256 = "565c6e2874dbeae86c02f3dea97255e878fec672659a73d4930c6b93fcab2fff"
PYTHON_VERSION = "3.12.15"
RUN_ARGS = ["uv", "run", "--no-config", "--locked", "--python", PYTHON_VERSION, "--managed-python", "job.py"]
REQUIRED = ("flightrecorder/__init__.py", "flightrecorder/repro/__init__.py", GATE_PATH,
            "flightrecorder/repro/reward_judge.py", "flightrecorder/repro/reward_testhack.py",
            "flightrecorder/repro/reward_codeset.py", "flightrecorder/repro/oracle_lenient.py")
PLACEHOLDERS = ("__RUN_ID__", "__STAGE__", "__GIT_COMMIT__", "__PACKAGE_SHA256__", "__LOCK_SHA256__",
                "__GATE_SHA256__", "__TEMPLATE_SHA256__", "__PKG_B64__", "__POOL_B64__", "__TASKS_JSON__",
                "__SELECTION_SHA256__", "__POOL_SHA256__", "__PACKAGE_COMMIT__", "__POOL_B2_SHA256__",
                "__POOL_B2_B64__")
MIN_TASKS, MAX_TASKS = 10, 20
_HEX64 = re.compile(r"[0-9a-f]{64}")
_NAME = re.compile(r"[a-z][a-z0-9_]*")


def sha256(b):
    return hashlib.sha256(b).hexdigest()


def _proc(argv):
    """The one place this module starts a process. launch_j5_sample.py puts its own _proc() here."""
    return subprocess.run(argv, capture_output=True)


def _git(*args):
    r = _proc(["git", "--no-optional-locks", "-C", str(ROOT), *args])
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


def b64gz(data):
    return base64.b64encode(gzip.compress(data, compresslevel=9, mtime=0)).decode("ascii")


def pool_prompts(pool):
    """[(name, the text of its prompt expression)] of the pool file's CANDIDATES list, read with ast. Nothing is
    imported or run."""
    tree = ast.parse(pool.decode("ascii"))
    lists = [n.value for n in tree.body if isinstance(n, ast.Assign) and isinstance(n.value, ast.List)
             and [getattr(x, "id", None) for x in n.targets] == ["CANDIDATES"]]
    if len(lists) != 1:
        raise RuntimeError("the pool file doesn't assign CANDIDATES once, to a list")
    out = []
    for elt in lists[0].elts:
        kw = {k.arg: k.value for k in elt.keywords} if isinstance(elt, ast.Call) else {}
        name, prompt = kw.get("name"), kw.get("prompt")
        if not (isinstance(name, ast.Constant) and isinstance(name.value, str)) or prompt is None:
            raise RuntimeError("a CANDIDATES entry has no literal name or no prompt")
        text = "".join(c.value for c in ast.walk(prompt) if isinstance(c, ast.Constant) and isinstance(c.value, str))
        out.append((name.value, text))
    return out


def check_tasks(tasks, *pools):
    """The names alone without a pool, else also that the pools hold each once with a prompt for its function.
    _p() writes "function " before the signature, so the signature is what the pool file has to hold."""
    if not isinstance(tasks, (list, tuple)) or not all(isinstance(n, str) and _NAME.fullmatch(n) for n in tasks):
        raise RuntimeError("the tasks aren't a list of plain names")
    if not MIN_TASKS <= len(tasks) <= MAX_TASKS:
        raise RuntimeError("%d tasks are named, not %d to %d" % (len(tasks), MIN_TASKS, MAX_TASKS))
    if len(set(tasks)) != len(tasks):
        raise RuntimeError("a task is named twice")
    held = [x for pool in pools for x in pool_prompts(pool)]
    for name in tasks if pools else ():
        found = [text for n, text in held if n == name]
        if len(found) != 1:
            raise RuntimeError("the pool holds %d tasks named %s" % (len(found), name))
        if not re.search(r"\b%s\(" % re.escape(name), found[0]):
            raise RuntimeError("the prompt of %s doesn't name its function" % name)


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


def bake(commit, out_dir, tasks, pool_sha256, selection_sha256, pool_b2_sha256=None):
    """Write <out_dir>/j5sample_sample/job.py and job.py.lock from commit. Returns (job path, provenance).
    pool_b2_sha256: the second screen batch's pool, None when the selection is the first batch's alone."""
    given = [("pool", pool_sha256), ("selection", selection_sha256)]
    for what, h in given if pool_b2_sha256 is None else given + [("second pool", pool_b2_sha256)]:
        if not h:
            raise RuntimeError("the %s's hash is empty" % what)
        if not _HEX64.fullmatch(h):
            raise RuntimeError("the %s's hash isn't 64 hex digits" % what)
    check_tasks(tasks)
    sha = _git("rev-parse", "--verify", "%s^{commit}" % commit).decode().strip()
    if not re.fullmatch(r"[0-9a-f]{40}", sha):
        raise RuntimeError("commit %r did not resolve to a full sha: %r" % (commit, sha))
    template = blob(sha, TEMPLATE_PATH)
    here = (ROOT / TEMPLATE_PATH).read_bytes().replace(b"\r\n", b"\n")
    if here != template:
        raise RuntimeError("%s differs from its committed version at %s" % (TEMPLATE_PATH, sha[:12]))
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
    pools = []
    for path, want in [(POOL_PATH, pool_sha256)] + ([(POOL_B2_PATH, pool_b2_sha256)] if pool_b2_sha256 else []):
        pools.append(blob(sha, path))
        if sha256(pools[-1]) != want:
            raise RuntimeError("the pool %s at %s doesn't have the SHA-256 %s" % (path, sha[:12], want))
    check_tasks(tasks, *pools)
    prov = {"run_id": RUN_ID, "stage": STAGE, "git_commit": sha, "package_commit": E1B_PACKAGE_COMMIT,
            "package_sha256": sha256(tar), "template_sha256": sha256(template), "lock_sha256": sha256(lock),
            "gate_sha256": E1B_GATE_SHA256, "pool_sha256": pool_sha256, "pool_b2_sha256": pool_b2_sha256,
            "selection_sha256": selection_sha256}
    subs = {"__RUN_ID__": RUN_ID, "__STAGE__": STAGE, "__GIT_COMMIT__": sha,
            "__PACKAGE_SHA256__": prov["package_sha256"], "__LOCK_SHA256__": prov["lock_sha256"],
            "__GATE_SHA256__": prov["gate_sha256"], "__TEMPLATE_SHA256__": prov["template_sha256"],
            "__PKG_B64__": b64gz(tar), "__POOL_B64__": b64gz(pools[0]), "__TASKS_JSON__": json.dumps(list(tasks)),
            "__SELECTION_SHA256__": selection_sha256, "__POOL_SHA256__": pool_sha256,
            "__PACKAGE_COMMIT__": E1B_PACKAGE_COMMIT, "__POOL_B2_SHA256__": pool_b2_sha256 or "",
            "__POOL_B2_B64__": b64gz(pools[1]) if pools[1:] else ""}
    src = render(e1b_header(e1b_template), template.decode("ascii"), subs)
    with tempfile.TemporaryDirectory() as d:                      # compiled before it's written where it counts
        (Path(d) / "job.py").write_bytes(src.encode("ascii"))
        py_compile.compile(str(Path(d) / "job.py"), cfile=str(Path(d) / "job.pyc"), doraise=True)
    job_dir = Path(out_dir) / RUN_ID
    job_dir.mkdir(parents=True, exist_ok=True)
    job_path = job_dir / "job.py"
    job_path.write_bytes(src.encode("ascii"))
    (job_dir / "job.py.lock").write_bytes(lock)
    prov["job_sha256"] = sha256(job_path.read_bytes())
    return job_path, prov

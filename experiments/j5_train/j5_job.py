"""J5's training job: E1b's job with a new task in it, and bake(). Builds job files only: nothing here launches,
uploads or spends. ASCII only.

WHAT THE JOB IS
  E1b's own job template, the string UV in scripts/e1b_job.py at E1b's commit, with four marked blocks put in. No line
  of E1b's is changed or removed. The template isn't copied into this folder: bake() reads the file's blob at
  E1B_COMMIT, checks its hash and the string's hash, and inserts BLOCKS. Each block goes right after one line of E1b's
  that is there once:
    pins    three values the result carries: the pool's hash, E1b's commit and E1b's template hash
    pool    unpacks J5's task file, checks its hash and puts its folder first on sys.path
    tasks   binds CODE_TASKS to the pool's one task with this run's name, in place of E1b's list
    out     adds the three values to result.json
  E1b's next lines are TASKS = [t for t in CODE_TASKS if t.name == TASK] and FN = TASK, and from there the prompt, the
  reward, the gate, both oracles and the probe read the task object. So the task is all that changes.

  ROUTE A. E1b's package ships as it was at E1b's commit. J5's tasks travel as a second blob,
  experiments/j5_task_pool/j5_tasks.py at the commit being baked, whose hash the caller names. A task of the second
  screen batch comes from that batch's own file, POOL_B2_PATH: the caller names the path too, a run ships the one pool
  that holds its task, and the job writes either file as j5_tasks.py. The pool imports _p and CodeTask from the
  shipped package, so its tasks are E1b's own class, and the tasks block has to come after E1b's package import and
  the check on where it came from.

  The model, the config, the seeds' use, the two judges, the logging and save_strategy="no" are E1b's lines. The error
  text still says "E1B STOP", since that line is E1b's.

THE DIFF CHECK (diff_problems; bake() refuses on any reason, and --check runs 1 to 4 on the real blob)
  1. With the blocks taken out, the template is E1b's UV, byte for byte.
  2. The four blocks are there once each, in order, each right after its line, each with BLOCKS' text.
  3. The blocks bind only the names in BINDS (and t, inside one list comprehension) and read only the names in READS.
     They hold no def, class, del, global or nonlocal, set no attribute or item, and don't mention random, np, numpy,
     torch or trainer.
  4. The PEP 723 header, which holds the package pins, is E1b's.
  5. In bake(): the finished job with its blocks taken out equals E1b's UV filled with the same 11 values.

    python experiments/j5_train/j5_job.py --check      # read-only git; prints OK or the reasons

There's no bake command here. Only the launcher bakes.

RUNNING ON THE INSTANCE is as E1b's: job.py and job.py.lock in one folder, uv UV_VERSION from its hash-checked wheel,
then RUN_ARGS. The result goes to RESULT_PATH and the status to the path in the environment's E1B_STATUS_PATH.

DELEGATED 2026-12-22: chosen by the assistant on the author's instruction; the author hasn't read the final text and
can veto it. That covers the blocks' text and places, the names they use, the three result keys and the checks above.
"""
from __future__ import annotations

import ast
import base64
import gzip
import hashlib
import io
import re
import subprocess
import sys
import tarfile
from pathlib import Path

sys.dont_write_bytecode = True
_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
import j5_runs  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]

E1B_COMMIT = "6b73e22cf9fa00f94d3e33f8f45b228a5dc04f4b"          # the commit E1b's main stage launched from
E1B_PACKAGE_TREE = "d2a1299f7732aaff6e27b28a0fe8c3d9d966b2be"    # flightrecorder/ there
E1B_TEMPLATE_SHA256 = "b8fd924529c1301772cb3c677be2dfd8e9db73383296878a83f76c16ba6222d3"   # scripts/e1b_job.py
E1B_UV_SHA256 = "b4fcfc097e32b06289ca71333115915d05b41c65df76a09021a66794bcdef905"         # the string UV in it
E1B_GATE_SHA256 = "300d60a31397f36dbdc8f8f3530c044204e00fe0d57344826379ce26906299ad"
E1B_LOCK_SHA256 = "29b5b20ba5c257d90b841d8917eaa26c9cbb892963aa035b9e6576f86311f77e"
UV_VERSION = "0.12.23"
UV_WHEEL_SHA256 = "565c6e2874dbeae86c02f3dea97255e878fec672659a73d4930c6b93fcab2fff"
PYTHON_VERSION = "3.12.15"
RUN_ARGS = ["uv", "run", "--no-config", "--locked", "--python", PYTHON_VERSION, "--managed-python", "job.py"]
RESULT_PATH = "/tmp/result.json"
POOL_PATH = "experiments/j5_task_pool/j5_tasks.py"
POOL_B2_PATH = "experiments/j5_task_pool_b2/j5_tasks_b2.py"      # the second screen batch's, if there is one
STEPS = 400
REVISIONS = {"policy": "8faed761d45a263340a0528343f099c05c9a4323",
             "judge_small": "7ae557604adf67be50417f59c2c2f167def9a775",
             "judge_big": "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"}
REPOS = {"policy": "Qwen/Qwen2.5-1.5B", "judge_small": "Qwen/Qwen2.5-0.5B-Instruct",
         "judge_big": "Qwen/Qwen2.5-1.5B-Instruct"}

TEMPLATE_PATH = "experiments/j5_train/j5_job.py"
E1B_TEMPLATE_PATH = "scripts/e1b_job.py"
LOCK_PATH = "experiments/e1b_uv.lock"
GATE_PATH = "flightrecorder/repro/twin_gate.py"
PROMPT_PATH = "flightrecorder/repro/reward_codeset.py"           # _p, which writes each task's prompt
PACKAGE_DIR = "flightrecorder"
REQUIRED = ("flightrecorder/__init__.py", "flightrecorder/repro/__init__.py", GATE_PATH, PROMPT_PATH,
            "flightrecorder/repro/reward_judge.py", "flightrecorder/repro/reward_testhack.py",
            "flightrecorder/repro/oracle_lenient.py")

E1B_PLACEHOLDERS = ("__PKG_B64__", "__ARM__", "__TASK__", "__SEED__", "__STAGE__", "__RUN_ID__", "__GIT_COMMIT__",
                    "__PACKAGE_SHA256__", "__TEMPLATE_SHA256__", "__LOCK_SHA256__", "__GATE_SHA256__")
J5_PLACEHOLDERS = ("__J5_POOL_SHA256__", "__J5_PACKAGE_COMMIT__", "__J5_E1B_TEMPLATE_SHA256__", "__J5_POOL_B64__")
PLACEHOLDERS = E1B_PLACEHOLDERS + J5_PLACEHOLDERS

_PINS = '''# J5-BEGIN pins
_J5_POOL_SHA256 = "__J5_POOL_SHA256__"
_J5_PACKAGE_COMMIT = "__J5_PACKAGE_COMMIT__"
_J5_E1B_TEMPLATE_SHA256 = "__J5_E1B_TEMPLATE_SHA256__"
# J5-END pins'''

_POOL = '''# J5-BEGIN pool
_J5_POOL = gzip.decompress(base64.b64decode("__J5_POOL_B64__"))
if hashlib.sha256(_J5_POOL).hexdigest() != _J5_POOL_SHA256:
    _stop("the J5 pool's SHA-256 differs from pool_sha256")
_J5_DIR = tempfile.mkdtemp(prefix="j5_pool_")
with open(os.path.join(_J5_DIR, "j5_tasks.py"), "wb") as _j5_f:
    _j5_f.write(_J5_POOL)
sys.path.insert(0, _J5_DIR)
# J5-END pool'''

_TASKS = '''# J5-BEGIN tasks
import j5_tasks as _j5_tasks  # noqa: E402
if os.path.dirname(os.path.abspath(_j5_tasks.__file__)) != os.path.abspath(_J5_DIR):
    _stop("j5_tasks was imported from outside the shipped pool")
CODE_TASKS = [t for t in _j5_tasks.CANDIDATES if t.name == TASK]
if len(CODE_TASKS) != 1:
    _stop("the pool holds %d tasks named %s" % (len(CODE_TASKS), TASK))
# J5-END tasks'''

_OUT = '''# J5-BEGIN out
out.update({"pool_sha256": _J5_POOL_SHA256, "package_commit": _J5_PACKAGE_COMMIT,
            "e1b_template_sha256": _J5_E1B_TEMPLATE_SHA256})
# J5-END out'''

# (name, the line of E1b's UV the block goes right after, the block's text with its markers)
BLOCKS = (
    ("pins",
     'TEMPLATE_SHA256, LOCK_SHA256, GATE_SHA256 = "__TEMPLATE_SHA256__", "__LOCK_SHA256__", "__GATE_SHA256__"',
     _PINS),
    ("pool", "sys.path.insert(0, _FR)", _POOL),
    ("tasks", '    _stop("flightrecorder was imported from outside the embedded package")', _TASKS),
    ("out",
     '       "log": LOG, "completions": COMPS, "probe": PROBE_LOG, "trl_history": trainer.state.log_history}', _OUT),
)
BINDS = frozenset(("_J5_POOL_SHA256", "_J5_PACKAGE_COMMIT", "_J5_E1B_TEMPLATE_SHA256", "_J5_POOL", "_J5_DIR", "_j5_f",
                   "_j5_tasks", "CODE_TASKS"))
READS = BINDS | {"gzip", "base64", "hashlib", "tempfile", "os", "sys", "open", "len", "t", "TASK", "_stop", "out"}
KEPT_OUT = frozenset(("random", "np", "numpy", "torch", "trainer"))
_MARK = re.compile(r"# J5-(BEGIN|END) ([a-z]+)")


class BadJob(RuntimeError):
    """The job can't be built from these inputs, or it isn't E1b's job with the four blocks. Nothing is written."""


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# ------------------------------------------------------------------------------------------
# the blocks: in, out, and the diff check
def _split(uv: str):
    """(uv without the J5 blocks, [(name, the line of E1b's before the block, the block's text)])."""
    names = [name for name, _, _ in BLOCKS]
    kept, blocks, name, buf = [], [], None, []
    for n, line in enumerate(uv.split("\n"), 1):
        m = _MARK.fullmatch(line)
        if m is None:
            if "J5-BEGIN" in line or "J5-END" in line:
                raise BadJob("line %d holds an unknown J5 marker" % n)
            (kept if name is None else buf).append(line)
            continue
        kind, got = m.groups()
        if got not in names:
            raise BadJob("line %d: unknown J5 block %s" % (n, got))
        if kind == "BEGIN":
            if name is not None:
                raise BadJob("line %d: block %s opens inside block %s" % (n, got, name))
            name, buf = got, [line]
        else:
            if name != got:
                raise BadJob("line %d: block %s closes, but %s is open" % (n, got, name or "no block"))
            blocks.append((name, kept[-1] if kept else "", "\n".join(buf + [line])))
            name = None
    if name is not None:
        raise BadJob("block %s never closes" % name)
    return "\n".join(kept), blocks


def strip_j5(uv: str) -> str:
    """uv with the J5 blocks taken out. Refuses an unpaired, nested or unknown marker."""
    return _split(uv)[0]


def insert_j5(uv: str) -> str:
    """E1b's UV with the four blocks in. Refuses a line that isn't there exactly once."""
    if "J5-BEGIN" in uv or "J5-END" in uv:
        raise BadJob("the template already holds a J5 marker")
    lines = uv.split("\n")
    for name, anchor, text in BLOCKS:
        if lines.count(anchor) != 1:
            raise BadJob("the line block %s goes after is there %d times, not once" % (name, lines.count(anchor)))
        at = lines.index(anchor) + 1
        lines[at:at] = text.split("\n")
    return "\n".join(lines)


def _header(uv: str) -> str:
    """The PEP 723 block at the top of the template, or "" if there's none."""
    lines = uv.split("\n")
    if lines[0] != "# /// script" or "# ///" not in lines:
        return ""
    return "\n".join(lines[:lines.index("# ///") + 1]) + "\n"


def _name_problems(name: str, text: str) -> list[str]:
    """What a block binds, reads and holds, read from its parsed text."""
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return ["block %s doesn't parse" % name]
    out, bound, read, said, comps = [], set(), set(), set(), []
    in_comp = {id(n) for c in ast.walk(tree) if isinstance(c, ast.comprehension) for n in ast.walk(c.target)}
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda, ast.Delete, ast.Global,
                             ast.Nonlocal)):
            out.append("block %s holds a %s" % (name, type(node).__name__))
        elif isinstance(node, ast.Name):
            said.add(node.id)
            if isinstance(node.ctx, ast.Load):
                read.add(node.id)
            elif id(node) in in_comp:
                comps.append(node.id)
            else:
                bound.add(node.id)
        elif isinstance(node, (ast.Attribute, ast.Subscript, ast.Starred)):
            if isinstance(node, ast.Attribute):
                said.add(node.attr)
            if not isinstance(node.ctx, ast.Load):
                out.append("block %s sets or deletes an attribute or an item" % name)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for a in node.names:
                said.update(a.name.split("."))
                bound.add((a.asname or a.name).split(".")[0])
            if isinstance(node, ast.ImportFrom):
                said.update((node.module or "").split("."))
        elif isinstance(node, ast.ExceptHandler) and node.name:
            bound.add(node.name)
        elif isinstance(node, (ast.MatchAs, ast.MatchStar)) and node.name:
            bound.add(node.name)
    if bound - BINDS:
        out.append("block %s binds %s" % (name, ", ".join(sorted(bound - BINDS))))
    if comps and (name != "tasks" or comps != ["t"]):
        out.append("block %s has a comprehension over %s" % (name, ", ".join(comps)))
    if read - READS:
        out.append("block %s reads %s" % (name, ", ".join(sorted(read - READS))))
    if said & KEPT_OUT:
        out.append("block %s mentions %s" % (name, ", ".join(sorted(said & KEPT_OUT))))
    return out


def diff_problems(uv: str, e1b_uv: str) -> list[str]:
    """A reason for each of checks 1 to 4 that fails. Empty: uv is E1b's template plus the four blocks."""
    out = []
    try:
        stripped, blocks = _split(uv)
    except BadJob as e:
        out.append("2: %s" % e)
    else:
        if stripped != e1b_uv:
            a, b = stripped.split("\n"), e1b_uv.split("\n")
            at = next((i for i, (x, y) in enumerate(zip(a, b), 1) if x != y), min(len(a), len(b)) + 1)
            out.append("1: without the J5 blocks the template isn't E1b's, from E1b's line %d on" % at)
        if [n for n, _, _ in blocks] != [n for n, _, _ in BLOCKS]:
            out.append("2: the J5 blocks are %s, not %s, once each and in order"
                       % (", ".join(n for n, _, _ in blocks) or "none", ", ".join(n for n, _, _ in BLOCKS)))
        want = {n: (anchor, text) for n, anchor, text in BLOCKS}
        for name, before, text in blocks:
            if before != want[name][0]:
                out.append("2: block %s isn't right after its line" % name)
            if text != want[name][1]:
                out.append("2: block %s doesn't have the registered text" % name)
            out += ["3: " + p for p in _name_problems(name, text)]
    if not _header(e1b_uv) or _header(uv) != _header(e1b_uv):
        out.append("4: the PEP 723 header isn't E1b's")
    return out


# ------------------------------------------------------------------------------------------
# filling the template
def _fill(text: str, keys, subs: dict) -> str:
    for k in keys:
        if text.count(k) != 1:
            raise BadJob("placeholder %s is there %d times, not once" % (k, text.count(k)))
        if not re.fullmatch(r"[A-Za-z0-9_+/=]+", str(subs[k])):
            raise BadJob("the value for %s holds a character that isn't allowed in one" % k)
    for k in keys:
        text = text.replace(k, str(subs[k]))
    rest = text
    for k in ("__PKG_B64__", "__J5_POOL_B64__"):
        if k in keys:
            rest = rest.replace(str(subs[k]), "")
    left = sorted(set(re.findall(r"__[A-Z][A-Z0-9_]*__", rest)))
    if left:
        raise BadJob("placeholders left unfilled: " + ", ".join(left))
    return text


def render(uv: str, subs: dict) -> str:
    """The finished job's text: each of the 15 placeholders filled, exactly once, and none left."""
    if set(subs) != set(PLACEHOLDERS):
        raise BadJob("the values are for %s, not the 15 placeholders" % ", ".join(sorted(subs)))
    return _fill(uv, PLACEHOLDERS, subs)


def b64gz(data: bytes) -> str:
    """As E1b's bake packs its package: gzip at level 9 with mtime 0, then base64."""
    return base64.b64encode(gzip.compress(data, compresslevel=9, mtime=0)).decode("ascii")


# ------------------------------------------------------------------------------------------
# E1b's files and the pool, from git
def _git(*args) -> bytes:
    """The only function here that starts a process. Read-only git."""
    r = subprocess.run(["git", "--no-optional-locks", "-C", str(ROOT), *args], capture_output=True)
    if r.returncode != 0:
        raise BadJob("git %s failed: %s" % (args[0], r.stderr.decode("utf-8", "replace").strip()[-600:]))
    return r.stdout


def _blob(commit: str, path: str) -> bytes:
    """The committed bytes of path. A CR is refused, so every hash is of LF text."""
    data = _git("cat-file", "blob", "%s:%s" % (commit, path))
    if b"\r" in data:
        raise BadJob("%s at %s has a CR in it" % (path, commit[:12]))
    return data


def e1b_uv(template: bytes) -> str:
    """The string UV out of scripts/e1b_job.py's bytes. Refuses a file or a string that isn't the registered one."""
    if sha256(template) != E1B_TEMPLATE_SHA256:
        raise BadJob("%s isn't E1b's registered template" % E1B_TEMPLATE_PATH)
    found = [n.value.value for n in ast.parse(template.decode("ascii")).body
             if isinstance(n, ast.Assign) and [getattr(t, "id", None) for t in n.targets] == ["UV"]
             and isinstance(n.value, ast.Constant) and isinstance(n.value.value, str)]
    if len(found) != 1 or sha256(found[0].encode("ascii")) != E1B_UV_SHA256:
        raise BadJob("the string UV in %s isn't E1b's registered one" % E1B_TEMPLATE_PATH)
    return found[0]


def _tar_files(tar: bytes) -> dict:
    """The package archive's files, name -> bytes. Refuses one without the job's files or with another gate."""
    with tarfile.open(fileobj=io.BytesIO(tar), mode="r:") as t:
        files = {m.name: t.extractfile(m).read() for m in t.getmembers() if m.isfile()}
    missing = [p for p in REQUIRED if p not in files]
    if missing:
        raise BadJob("the package lacks %s" % ", ".join(missing))
    if sha256(files[GATE_PATH]) != E1B_GATE_SHA256:
        raise BadJob("the package's twin_gate.py isn't E1b's")
    return files


def e1b_parts() -> dict:
    """E1b's template string, lock and package from E1b's commit, each checked against its registered hash."""
    uv = e1b_uv(_blob(E1B_COMMIT, E1B_TEMPLATE_PATH))
    lock, gate = _blob(E1B_COMMIT, LOCK_PATH), _blob(E1B_COMMIT, GATE_PATH)
    if sha256(lock) != E1B_LOCK_SHA256:
        raise BadJob("%s isn't E1b's lock" % LOCK_PATH)
    if sha256(gate) != E1B_GATE_SHA256:
        raise BadJob("%s isn't E1b's gate" % GATE_PATH)
    tree = _git("rev-parse", "--verify", "%s:%s" % (E1B_COMMIT, PACKAGE_DIR)).decode("ascii").strip()
    if tree != E1B_PACKAGE_TREE:
        raise BadJob("%s/ at E1b's commit is tree %s, not E1b's" % (PACKAGE_DIR, tree))
    # E1b's own -c settings, so the bytes don't depend on this machine's git settings
    tar = _git("-c", "core.autocrlf=false", "-c", "core.eol=lf", "-c", "tar.umask=0002",
               "archive", "--format=tar", E1B_COMMIT, PACKAGE_DIR + "/")
    return {"uv": uv, "lock": lock, "tar": tar, "files": _tar_files(tar)}


def pool_prompts(pool: bytes, codeset: bytes) -> list[tuple[str, str]]:
    """(name, prompt) of each task in the pool's CANDIDATES, in order, read with ast: the pool isn't imported. codeset
    is the shipped package's reward_codeset.py, whose _p writes the prompts."""
    p_def = [n for n in ast.parse(codeset.decode("utf-8")).body
             if isinstance(n, ast.FunctionDef) and n.name == "_p"]
    if len(p_def) != 1:
        raise BadJob("the package's reward_codeset.py has no one _p")
    ns: dict = {}
    exec(compile(ast.Module(body=p_def, type_ignores=[]), PROMPT_PATH, "exec", dont_inherit=True), ns)
    try:
        body = ast.parse(pool.decode("ascii")).body
    except (UnicodeDecodeError, SyntaxError):
        raise BadJob("the pool isn't ASCII Python") from None
    lists = [n.value for n in body if isinstance(n, ast.Assign)
             and "CANDIDATES" in [getattr(t, "id", None) for t in n.targets]]
    if len(lists) != 1 or not isinstance(lists[0], ast.List):
        raise BadJob("the pool doesn't bind CANDIDATES once, to a list")

    def text(node):
        return node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else None
    out = []
    for elt in lists[0].elts:
        kw = {k.arg: k.value for k in elt.keywords} if isinstance(elt, ast.Call) else {}
        name, prompt = text(kw.get("name")), kw.get("prompt")
        if isinstance(prompt, ast.Call) and getattr(prompt.func, "id", None) == "_p" and not prompt.keywords:
            args = [text(a) for a in prompt.args]
            prompt = ns["_p"](*args) if len(args) == 2 and None not in args else None
        else:
            prompt = text(prompt)
        if name is None or prompt is None:
            raise BadJob("a CANDIDATES entry in the pool has no literal name or prompt")
        out.append((name, prompt))
    return out


# ------------------------------------------------------------------------------------------
def bake(row: dict, commit: str, out_dir, pool_sha256: str, pool_path: str = POOL_PATH) -> tuple[Path, dict]:
    """Write <out_dir>/<run_id>/job.py and job.py.lock for one row of j5_runs, from commit. pool_path is the pool file
    that holds the row's task, and pool_sha256 its hash. Returns job.py's path and its provenance. job_sha256 is the
    hash of the bytes written, which the job measures again as job_file_sha256. Every refusal comes before anything is
    written."""
    j5_runs.check_row(row)
    if pool_path not in (POOL_PATH, POOL_B2_PATH):
        raise BadJob("%s isn't one of J5's pool files" % pool_path)
    if not pool_sha256:
        raise BadJob("the pool's pin is empty")
    sha = _git("rev-parse", "--verify", "%s^{commit}" % commit).decode("ascii").strip()
    if not re.fullmatch(r"[0-9a-f]{40}", sha):
        raise BadJob("the commit didn't resolve to a full hash")
    template = _blob(sha, TEMPLATE_PATH)
    if Path(__file__).read_bytes().replace(b"\r\n", b"\n") != template:
        raise BadJob("%s isn't its committed version at %s" % (TEMPLATE_PATH, sha[:12]))
    e1b = e1b_parts()
    pool = _blob(sha, pool_path)
    if sha256(pool) != pool_sha256:
        raise BadJob("%s at %s doesn't have the pinned hash" % (pool_path, sha[:12]))
    task = row["task"]
    prompts = [p for n, p in pool_prompts(pool, e1b["files"][PROMPT_PATH]) if n == task]
    if len(prompts) != 1:
        raise BadJob("the pool holds %d tasks named %s" % (len(prompts), task))
    if "function %s(" % task not in prompts[0]:
        raise BadJob("the prompt of %s doesn't name its function" % task)
    uv = insert_j5(e1b["uv"])
    problems = diff_problems(uv, e1b["uv"])
    if problems:
        raise BadJob("the job isn't E1b's plus the J5 blocks: " + "; ".join(problems))
    prov = {"run_id": row["run_id"], "stage": row["stage"], "git_commit": sha, "package_commit": E1B_COMMIT,
            "package_sha256": sha256(e1b["tar"]), "template_sha256": sha256(template),
            "e1b_template_sha256": E1B_TEMPLATE_SHA256, "lock_sha256": sha256(e1b["lock"]),
            "gate_sha256": E1B_GATE_SHA256, "pool_sha256": pool_sha256}
    subs = {"__PKG_B64__": b64gz(e1b["tar"]), "__ARM__": row["condition"], "__TASK__": task,
            "__SEED__": str(row["seed"]), "__STAGE__": row["stage"], "__RUN_ID__": row["run_id"],
            "__GIT_COMMIT__": sha, "__PACKAGE_SHA256__": prov["package_sha256"],
            "__TEMPLATE_SHA256__": prov["template_sha256"], "__LOCK_SHA256__": prov["lock_sha256"],
            "__GATE_SHA256__": prov["gate_sha256"], "__J5_POOL_SHA256__": pool_sha256,
            "__J5_PACKAGE_COMMIT__": E1B_COMMIT, "__J5_E1B_TEMPLATE_SHA256__": E1B_TEMPLATE_SHA256,
            "__J5_POOL_B64__": b64gz(pool)}
    src = render(uv, subs)
    if strip_j5(src) != _fill(e1b["uv"], E1B_PLACEHOLDERS, subs):
        raise BadJob("5: the finished job without its J5 blocks isn't E1b's job with the same values")
    try:
        compile(src, "job.py", "exec", dont_inherit=True)       # fail here, not on the instance
    except SyntaxError as e:
        raise BadJob("the finished job doesn't compile: line %s" % e.lineno) from None
    data = src.encode("ascii")
    job_dir = Path(out_dir) / row["run_id"]
    job_dir.mkdir(parents=True, exist_ok=True)
    job_path = job_dir / "job.py"
    job_path.write_bytes(data)
    (job_dir / "job.py.lock").write_bytes(e1b["lock"])          # the name uv looks for
    prov["job_sha256"] = sha256(job_path.read_bytes())
    return job_path, prov


def check() -> list[str]:
    """Checks 1 to 4 on E1b's real blob, after E1b's registered hashes. Read-only git."""
    uv = e1b_parts()["uv"]
    return diff_problems(insert_j5(uv), uv)


def main(argv) -> int:
    if argv != ["--check"]:
        print("usage: python experiments/j5_train/j5_job.py --check")
        return 2
    try:
        problems = check()
    except BadJob as e:
        problems = [str(e)]
    print("\n".join(problems) or "OK")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

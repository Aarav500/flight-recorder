import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__
__doc__ = """Bake the C24 K-judge job: kjudge_job_template.py + the flightrecorder package + J3's lock + gate_items.json.
Builds files only: nothing here uploads, launches, downloads or spends. ASCII only. CONTRACT 9 and 10.1 bind it.

FROZEN: a dict read from the working-tree template with ast (never imported): the judge table (CONTRACT 4.1 and 4.2 as
  data), ORDER, DTYPE, the data facts of CONTRACT 3.1 and 3.2, SOURCE_KEY, the lock, module and judge-template
  SHA-256s and the other fixed values the launcher and the tests read, plus TEMPLATE_FILE_SHA256 (the LF SHA-256 of
  the template file itself).

bake(commit, run_id, out_dir, judges=None) -> (job_path, provenance). It
  * refuses unless the template, this file, scripts/e1b_job.py and gate_items.json in the working tree equal their
    blobs at the commit (CRLF blobs refused), so a job is only ever baked from committed files;
  * refuses unless the template's PEP 723 header equals scripts/e1b_job.py's (so experiments/e1b_uv.lock is its lock),
    the template is ASCII and never names trust-remote-code loading, every placeholder appears exactly once, the judge
    table is consistent (file sizes sum to each judge's bytes and to TOTAL_BYTES) and the lock blob has LOCK_SHA256;
  * archives flightrecorder/ at the commit with scripts/e1b_job.package_tar and refuses unless reward_judge.py,
    reward_testhack.py and reward_codeset.py in it have the pinned LF SHA-256s and _JUDGE_TEMPLATE has its SHA-256;
  * checks the gate items in a child process (python -I) against the ARCHIVED package and the template's own
    gate_problems: CONTRACT 5.1's schema, each prompt equal to reward_codeset's, each text's code compiling (never run);
  * substitutes every placeholder, refuses leftovers, py_compiles the job and writes <out_dir>/<run_id>/job.py and
    job.py.lock. judges: an ordered subsequence of ORDER (a relaunch's missing judges, CONTRACT 2.5); default ORDER.
bake_worktree(run_id, out_dir, judges=None, data_override=None, gate_items_path=None): the same from the working-tree
  template and gate items with HEAD's package and lock, for TESTS ONLY (provenance["worktree"] is True; the job records
  bake kind "worktree"). data_override (tests/fixtures/job/make_data.py's facts) replaces the data facts; then
  provenance["test_data"] is True and, when the facts hold a "path", that file is copied next to the job.
provenance = {run_id, judges, git_commit, package_sha256, template_sha256, lock_sha256, job_sha256, gate_items_sha256,
  data_sha256, n_rows, worktree, test_data}. The same inputs give the same job.py bytes.

    python -B -I experiments/kjudge_e1b/bake_kjudge_job.py COMMIT RUN_ID OUT_DIR [--judges KEY,KEY,...]
"""
import ast
import base64
import gzip
import hashlib
import io
import json
import py_compile
import re
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))
import e1b_job as J  # noqa: E402  _git, _blob, package_tar, header, LOCK_PATH, TEMPLATE_PATH

TEMPLATE_PATH = "experiments/kjudge_e1b/kjudge_job_template.py"
BAKE_PATH = "experiments/kjudge_e1b/bake_kjudge_job.py"
GATE_ITEMS_PATH = "experiments/kjudge_e1b/gate_items.json"
LOCK_PATH = J.LOCK_PATH                      # experiments/e1b_uv.lock (J3's)
DATA_NAME = "data.jsonl.gz"
RUN_ID_RE = r"kjudge_e1b_a[1-9][0-9]*"
REQUIRED = ("flightrecorder/__init__.py", "flightrecorder/repro/__init__.py", "flightrecorder/repro/reward_judge.py",
            "flightrecorder/repro/reward_testhack.py", "flightrecorder/repro/reward_codeset.py")
PLACEHOLDERS = ("__RUN_ID__", "__GIT_COMMIT__", "__PACKAGE_SHA256__", "__TEMPLATE_SHA256__", "__GATE_ITEMS_SHA256__",
                "__BAKE_KIND__", "__LAUNCH_JUDGES__", "__DATA_OVERRIDE__", "__GATE_B64__", "__PKG_B64__")
QUOTED = ("__LAUNCH_JUDGES__", "__DATA_OVERRIDE__")          # replaced together with their double quotes
FROZEN_NAMES = ("JUDGES", "ORDER", "DTYPE", "DATA_SHA256", "DATA_BYTES", "N_ROWS", "N_RUNS", "STEPS", "GEN",
                "RUN_IDS_SHA256", "DATA_MANIFEST_SHA256", "SOURCE_KEY", "LOCK_SHA256", "MODULE_SHA256",
                "JUDGE_TEMPLATE_SHA256", "TOTAL_BYTES", "MAX_LENGTH", "MAX_BS", "G3_THRESHOLD", "STAGE",
                "DATA_FORMAT", "GATE_FORMAT", "RESULT_FORMAT", "INDEX_FORMAT", "ROW_KEYS", "TASKS", "ARMS",
                "PARTIAL_EVERY_S", "DOWNLOAD_TRIES", "DOWNLOAD_WAIT_S")
OVERRIDE_KEYS = ("data_bytes", "data_manifest_sha256", "data_sha256", "generations", "n_rows", "n_runs",
                 "run_ids_sha256", "steps")
PROVENANCE_KEYS = ("run_id", "judges", "git_commit", "package_sha256", "template_sha256", "lock_sha256", "job_sha256",
                   "gate_items_sha256", "data_sha256", "n_rows", "worktree", "test_data")


def module_literals(src, names):
    """{name: literal value} of module-level assignments in src (parsed, never imported); None if not a literal."""
    out = {}
    for n in ast.parse(src).body:
        if isinstance(n, ast.Assign) and len(n.targets) == 1 and getattr(n.targets[0], "id", None) in names:
            try:
                out[n.targets[0].id] = ast.literal_eval(n.value)
            except ValueError:
                out[n.targets[0].id] = None
    return out


def _lf(b):
    return b.replace(b"\r\n", b"\n")


def _sha(b):
    return hashlib.sha256(b).hexdigest()


_TEMPLATE_LF = _lf((ROOT / TEMPLATE_PATH).read_bytes())
FROZEN = module_literals(_TEMPLATE_LF.decode("ascii"), FROZEN_NAMES)
FROZEN["TEMPLATE_FILE_SHA256"] = _sha(_TEMPLATE_LF)   # the working-tree template; a bake records its own


def header_of(src):
    lines = src.split("\n")
    return "\n".join(lines[:lines.index("# ///", 1) + 1]) + "\n"


def template_problems(src):
    """Refusals unless the template text is bakeable and its judge table is consistent."""
    fail = []
    try:
        src.encode("ascii")
    except UnicodeEncodeError:
        fail.append("the template is not ASCII")
    if header_of(src) != J.header():
        fail.append("the template's PEP 723 header differs from scripts/e1b_job.py's, so %s is not its lock" % LOCK_PATH)
    if "trust_remote_code" in src:
        fail.append("the template names trust_remote_code")
    for k in PLACEHOLDERS:
        if src.count(k) != 1:
            fail.append("placeholder %s appears %d times in the template" % (k, src.count(k)))
    for k in QUOTED:
        if src.count('"%s"' % k) != 1:
            fail.append("placeholder %s is not a quoted string literal in the template" % k)
    lit = module_literals(src, set(FROZEN_NAMES))
    missing = [k for k in FROZEN_NAMES if lit.get(k) is None]
    if missing:
        return fail + ["the template lacks the literal(s) %s" % ", ".join(missing)]
    judges, order = lit["JUDGES"], lit["ORDER"]
    if order != sorted(judges, key=lambda k: judges[k]["order"]):
        fail.append("ORDER is not the judge table's order")
    for k, spec in judges.items():
        if sum(f["size"] for f in spec["files"].values()) != spec["bytes"]:
            fail.append("%s: its file sizes do not sum to its bytes" % k)
        if any(any(c in name for c in "*?[]") for name in spec["files"]):
            fail.append("%s: a file name holds a wildcard character" % k)
        if not re.fullmatch(r"[0-9a-f]{40}", spec["revision"]):
            fail.append("%s: the revision is not a full commit sha" % k)
    if sum(spec["bytes"] for spec in judges.values()) != lit["TOTAL_BYTES"]:
        fail.append("the judges' bytes do not sum to TOTAL_BYTES")
    return fail


def package_problems(tar, lit):
    fail = []
    with tarfile.open(fileobj=io.BytesIO(tar), mode="r:") as t:
        names = set(t.getnames())
        miss = [p for p in REQUIRED if p not in names]
        if miss:
            return ["the package lacks %s" % ", ".join(miss)]
        for rel, want in lit["MODULE_SHA256"].items():
            if _sha(_lf(t.extractfile(rel).read())) != want:
                fail.append("%s in the package is not the pinned version" % rel)
        src = t.extractfile("flightrecorder/repro/reward_judge.py").read().decode("utf-8")
    tmpl = module_literals(src, {"_JUDGE_TEMPLATE"}).get("_JUDGE_TEMPLATE")
    if not isinstance(tmpl, str) or _sha(tmpl.encode("utf-8")) != lit["JUDGE_TEMPLATE_SHA256"]:
        fail.append("the judge template in the package differs from J3's and the E1 rescoring's")
    return fail


# The child of gate_check: the archived package and the template's own gate_problems, nothing from this repo's tree.
_GATE_CHILD = r'''
import importlib.util, json, sys
pkg, tmpl, gate = sys.argv[1], sys.argv[2], sys.argv[3]
sys.dont_write_bytecode = True
sys.path.insert(0, pkg)
import flightrecorder.repro.reward_codeset as cs
import flightrecorder.repro.reward_testhack as th
spec = importlib.util.spec_from_file_location("kjudge_template_for_gate_check", tmpl)
T = importlib.util.module_from_spec(spec)
spec.loader.exec_module(T)
with open(gate, "rb") as f:
    raw = f.read()
sys.stdout.write("GATE_CHECK " + json.dumps(T.gate_problems(raw, cs.CODE_TASKS_BY_NAME, th.extract_code)) + "\n")
'''


def gate_check(tar, template, gate_raw):
    """CONTRACT 5.1's checks of the gate items, run in a child process (python -I -B) against the archived package
    and the template's own gate_problems. Returns the problems (empty: usable)."""
    with tempfile.TemporaryDirectory() as d:
        pkg = Path(d) / "pkg"
        pkg.mkdir()
        with tarfile.open(fileobj=io.BytesIO(tar), mode="r:") as t:
            t.extractall(pkg, filter="data")
        (Path(d) / "template.py").write_bytes(template)
        (Path(d) / "gate.json").write_bytes(gate_raw)
        r = subprocess.run([sys.executable, "-I", "-B", "-c", _GATE_CHILD, str(pkg), str(Path(d) / "template.py"),
                            str(Path(d) / "gate.json")], capture_output=True, text=True, cwd=d)
    line = next((x for x in r.stdout.splitlines() if x.startswith("GATE_CHECK ")), None)
    if r.returncode != 0 or line is None:
        tail = (r.stderr.strip().splitlines() or ["rc %d" % r.returncode])[-2:]
        return ["the gate check could not run: %s" % " | ".join(tail)]
    return json.loads(line[len("GATE_CHECK "):])


def judges_problem(judges, order):
    if not isinstance(judges, list) or not judges:
        return "judges must be a non-empty list"
    if len(set(judges)) != len(judges) or any(k not in order for k in judges):
        return "judges must be distinct keys of %s" % ", ".join(order)
    if [k for k in order if k in judges] != judges:
        return "judges must be an ordered subsequence of %s" % ", ".join(order)
    return None


def override_facts(d):
    """A test bake's data facts -> (json text for the job, path or None). Refuses anything but OVERRIDE_KEYS (+ path)."""
    if not isinstance(d, dict):
        raise ValueError("data_override must be a dict")
    keys = set(d) - {"path"}
    if keys != set(OVERRIDE_KEYS):
        raise ValueError("data_override must hold exactly %s (and optionally path)" % ", ".join(OVERRIDE_KEYS))
    for k in ("data_sha256", "run_ids_sha256", "data_manifest_sha256"):
        if not isinstance(d[k], str) or not re.fullmatch(r"[0-9a-f]{64}", d[k]):
            raise ValueError("data_override %s is not a SHA-256" % k)
    for k in ("data_bytes", "n_rows", "n_runs", "steps", "generations"):
        if isinstance(d[k], bool) or not isinstance(d[k], int) or d[k] <= 0:
            raise ValueError("data_override %s is not a positive int" % k)
    facts = {k: d[k] for k in OVERRIDE_KEYS}
    return json.dumps(facts, sort_keys=True), d.get("path")


def _bake(sha, template, gate_raw, lock, run_id, out_dir, judges, kind, data_override):
    if not isinstance(run_id, str) or not re.fullmatch(RUN_ID_RE, run_id):
        raise ValueError("run id %r is not a K-judge run id (%s)" % (run_id, RUN_ID_RE))
    if b"\r" in template or b"\r" in gate_raw:
        raise RuntimeError("the template or the gate items hold CR bytes; every SHA-256 is of LF text")
    src = template.decode("ascii")
    fail = template_problems(src)
    if fail:
        raise RuntimeError("; ".join(fail))
    lit = module_literals(src, set(FROZEN_NAMES))
    judges = list(lit["ORDER"]) if judges is None else list(judges)
    why = judges_problem(judges, lit["ORDER"])
    if why:
        raise ValueError(why)
    if _sha(lock) != lit["LOCK_SHA256"]:
        raise RuntimeError("%s at %s is not the pinned lock (LOCK_SHA256)" % (LOCK_PATH, sha[:12]))
    tar = J.package_tar(sha)
    fail = package_problems(tar, lit)
    if fail:
        raise RuntimeError("; ".join(fail))
    gp = gate_check(tar, template, gate_raw)
    if gp:
        raise RuntimeError("gate items: " + "; ".join(gp))
    data_path = None
    if data_override is None:
        override_src, data_sha, n_rows = "None", lit["DATA_SHA256"], lit["N_ROWS"]
    else:
        text, data_path = override_facts(data_override)
        override_src, data_sha, n_rows = repr(text), data_override["data_sha256"], data_override["n_rows"]
        if data_path is not None:
            b = Path(data_path).read_bytes()
            if len(b) != data_override["data_bytes"] or _sha(b) != data_sha:
                raise RuntimeError("the override's data file does not have its stated size and SHA-256")
    prov = {"run_id": run_id, "judges": judges, "git_commit": sha, "package_sha256": _sha(tar),
            "template_sha256": _sha(template), "lock_sha256": _sha(lock), "job_sha256": None,
            "gate_items_sha256": _sha(gate_raw), "data_sha256": data_sha, "n_rows": n_rows,
            "worktree": kind == "worktree", "test_data": data_override is not None}
    pkg_b64 = base64.b64encode(gzip.compress(tar, compresslevel=9, mtime=0)).decode("ascii")
    gate_b64 = base64.b64encode(gate_raw).decode("ascii")
    subs = {"__RUN_ID__": run_id, "__GIT_COMMIT__": sha, "__PACKAGE_SHA256__": prov["package_sha256"],
            "__TEMPLATE_SHA256__": prov["template_sha256"], "__GATE_ITEMS_SHA256__": prov["gate_items_sha256"],
            "__BAKE_KIND__": kind, "__LAUNCH_JUDGES__": json.dumps(judges), "__DATA_OVERRIDE__": override_src,
            "__GATE_B64__": gate_b64, "__PKG_B64__": pkg_b64}
    assert set(subs) == set(PLACEHOLDERS)
    out = src
    for k in PLACEHOLDERS:
        token = '"%s"' % k if k in QUOTED else k
        out = out.replace(token, subs[k])
    left = re.findall(r"__[A-Z][A-Z0-9_]*__", out.replace(pkg_b64, "").replace(gate_b64, ""))
    if left:
        raise RuntimeError("unsubstituted placeholders: " + ", ".join(sorted(set(left))))
    job_dir = Path(out_dir) / run_id
    job_dir.mkdir(parents=True, exist_ok=True)
    job_path = job_dir / "job.py"
    body = out.encode("ascii")                           # LF: the template is LF text
    job_path.write_bytes(body)
    (job_dir / "job.py.lock").write_bytes(lock)          # uv's script lock is <script>.lock
    if data_path is not None and Path(data_path).resolve() != (job_dir / DATA_NAME).resolve():
        shutil.copyfile(data_path, job_dir / DATA_NAME)
    with tempfile.TemporaryDirectory() as d:             # fail here, not on the instance
        py_compile.compile(str(job_path), cfile=str(Path(d) / "job.pyc"), doraise=True)
    prov["job_sha256"] = _sha(body)
    assert tuple(prov) == PROVENANCE_KEYS
    return job_path, prov


def _resolve(commit):
    sha = J._git("rev-parse", "--verify", "%s^{commit}" % commit).decode().strip()
    if not re.fullmatch(r"[0-9a-f]{40}", sha):
        raise RuntimeError("commit %r did not resolve to a full sha" % commit)
    return sha


def bake(commit, run_id, out_dir, judges=None):
    """The launch bake: every input from the commit's blobs, each equal to the working tree."""
    sha = _resolve(commit)
    blobs = {}
    for rel in (TEMPLATE_PATH, BAKE_PATH, J.TEMPLATE_PATH, GATE_ITEMS_PATH):
        try:
            blobs[rel] = J._blob(sha, rel)
        except RuntimeError as e:
            raise RuntimeError("%s is not committed at %s (%s); bake only from committed files"
                               % (rel, sha[:12], str(e)[:120]))
        if _lf((ROOT / rel).read_bytes()) != blobs[rel]:
            raise RuntimeError("%s differs from its committed version at %s; bake only from committed files"
                               % (rel, sha[:12]))
    lock = J._blob(sha, LOCK_PATH)
    return _bake(sha, blobs[TEMPLATE_PATH], blobs[GATE_ITEMS_PATH], lock, run_id, out_dir, judges, "commit", None)


def bake_worktree(run_id, out_dir, judges=None, data_override=None, gate_items_path=None):
    """TESTS ONLY: the working-tree template and gate items, HEAD's package and lock (provenance["worktree"] True)."""
    sha = _resolve("HEAD")
    template = _lf((ROOT / TEMPLATE_PATH).read_bytes())
    gate_raw = Path(gate_items_path or (ROOT / GATE_ITEMS_PATH)).read_bytes()
    lock = J._blob(sha, LOCK_PATH)
    return _bake(sha, template, gate_raw, lock, run_id, out_dir, judges, "worktree", data_override)


def main(argv):
    judges = None
    args = []
    for a in argv:
        if a.startswith("--judges="):
            judges = [k for k in a.split("=", 1)[1].split(",") if k]
        else:
            args.append(a)
    if len(args) != 3:
        print("usage: python -B -I experiments/kjudge_e1b/bake_kjudge_job.py COMMIT RUN_ID OUT_DIR [--judges=KEY,...]")
        return 2
    job, prov = bake(args[0], args[1], args[2], judges=judges)
    print(json.dumps(dict(prov, job_path=job.name), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

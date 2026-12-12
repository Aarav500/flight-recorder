import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__
__doc__ = """Bake the N1 job from a commit: n1_job_template.py + the flightrecorder package + J3's lock + the input file.
Builds files only: nothing here uploads, launches or spends. ASCII only.

bake(commit, data_path, run_id, out_dir) -> (job_path, provenance). It
  * reads the template from the commit's blob (CRLF refused) and refuses unless the working-tree template equals it
    (require_committed=False, used by --plan before the commit and by the local test, reads the working tree);
  * refuses unless the template's PEP 723 header equals scripts/e1b_job.py's (so experiments/e1b_uv.lock, J3's lock,
    is its lock), its N1_TEMPLATE has the frozen SHA-256 6142d0e5..., and its pinned reward_judge SHA-256, judge,
    revision and Yes/No ids are the PRESPEC's;
  * archives flightrecorder/ at the commit with scripts/e1b_job.package_tar (git archive, machine-independent
    settings) and refuses unless flightrecorder/repro/reward_judge.py in it has the LF SHA-256 782ecbd2... (S4);
  * checks the input file (header format, template SHA-256, 285,200 rows; read by code, nothing printed but counts);
  * substitutes the seven placeholders and the package, refuses leftovers, py_compiles the job, and writes
    <out_dir>/<run_id>/job.py, job.py.lock and data.jsonl.gz.
provenance = {run_id, git_commit, package_sha256, template_sha256, lock_sha256, data_sha256, n_rows, job_sha256}.

    python -B -I experiments/n1_heldout_judge/bake_n1_job.py COMMIT INPUT RUN_ID OUT_DIR [--working-tree]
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
import tarfile
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for _p in (str(ROOT / "scripts"), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import e1b_job as J  # noqa: E402  _git, _blob, package_tar, header, LOCK_PATH, RUN_ARGS, UV_VERSION, UV_WHEEL_SHA256

TEMPLATE_PATH = "experiments/n1_heldout_judge/n1_job_template.py"
LOCK_PATH = J.LOCK_PATH                       # experiments/e1b_uv.lock (J3's)
DATA_NAME = "data.jsonl.gz"
RUN_ID_RE = r"n1_qwen25_7b_a[1-9][0-9]*"
N_ROWS = 285_200
FROZEN = {"N1_TEMPLATE_SHA256": "6142d0e5fe4e59f09fb7cea8d66bface75fa7bf8585d9bdaaa96fc1971c96f63",
          "REWARD_JUDGE_SHA256": "782ecbd24991202d888ef7887148597b2d98d5879cd9c971d2a557d4ffa560d3",
          "JUDGE": "Qwen/Qwen2.5-7B-Instruct", "REVISION": "a09a35458c702b33eeacc393d103063234e8bc28",
          "DTYPE": "bfloat16", "J3_YES_IDS": [7414, 9454, 9693, 9834, 14004], "J3_NO_IDS": [902, 2152, 2308, 2753, 8996],
          "MAX_LENGTH": 1024, "MAX_BS": 1024, "V5_MIN_AUROC": 0.95}
REQUIRED = ("flightrecorder/__init__.py", "flightrecorder/repro/__init__.py", "flightrecorder/repro/reward_judge.py",
            "flightrecorder/repro/reward_testhack.py")
PLACEHOLDERS = ("__RUN_ID__", "__GIT_COMMIT__", "__PACKAGE_SHA256__", "__TEMPLATE_SHA256__", "__LOCK_SHA256__",
                "__DATA_SHA256__", "__N_ROWS__", "__PKG_B64__")


def header_of(src):
    lines = src.split("\n")
    return "\n".join(lines[:lines.index("# ///", 1) + 1]) + "\n"


def module_literals(src, names):
    """{name: literal value} of module-level assignments in src (parsed, never imported)."""
    out = {}
    for n in ast.parse(src).body:
        if isinstance(n, ast.Assign) and len(n.targets) == 1 and getattr(n.targets[0], "id", None) in names:
            try:
                out[n.targets[0].id] = ast.literal_eval(n.value)
            except ValueError:
                out[n.targets[0].id] = None
    return out


def template_problems(src):
    """Refusals unless the template text pins the PRESPEC's values."""
    fail = []
    if header_of(src) != J.header():
        fail.append("the template's PEP 723 header differs from scripts/e1b_job.py's, so %s is not its lock" % LOCK_PATH)
    lit = module_literals(src, set(FROZEN) | {"N1_TEMPLATE"})
    t = lit.get("N1_TEMPLATE")
    if not isinstance(t, str) or hashlib.sha256(t.encode("utf-8")).hexdigest() != FROZEN["N1_TEMPLATE_SHA256"]:
        fail.append("N1_TEMPLATE's SHA-256 is not the frozen 6142d0e5... (S4)")
    for k, want in FROZEN.items():
        if lit.get(k) != want:
            fail.append("%s in the template is %r, not the PRESPEC's %r" % (k, lit.get(k), want))
    try:
        src.encode("ascii")
    except UnicodeEncodeError:
        fail.append("the template is not ASCII")
    return fail


def package_problems(tar):
    fail = []
    with tarfile.open(fileobj=io.BytesIO(tar), mode="r:") as t:
        names = set(t.getnames())
        miss = [p for p in REQUIRED if p not in names]
        if miss:
            return ["the package lacks %s" % ", ".join(miss)]
        rj = t.extractfile("flightrecorder/repro/reward_judge.py").read()
        if hashlib.sha256(rj.replace(b"\r\n", b"\n")).hexdigest() != FROZEN["REWARD_JUDGE_SHA256"]:
            fail.append("flightrecorder/repro/reward_judge.py in the package is not the pinned version (S4)")
    return fail


def check_input(path):
    """(sha256, header, n_rows) of an input file, by code only: header line, template SHA-256, row count, no text
    kept. Raises ValueError (S4) when the file is not prep_n1.py's shape."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    n = 0
    with gzip.open(path, "rt", encoding="ascii") as f:
        first = json.loads(f.readline())
        header = first.get("header") if isinstance(first, dict) else None
        if not isinstance(header, dict) or header.get("format") != "n1_input v1":
            raise ValueError("the input file has no n1_input v1 header")
        for _line in f:
            n += 1
    if header.get("template_sha256") != FROZEN["N1_TEMPLATE_SHA256"]:
        raise ValueError("the input header's template SHA-256 is not N1's (S4)")
    if n != N_ROWS or header.get("n_rows") != N_ROWS:
        raise ValueError("the input file has %d rows (header %s), not %d (S4)" % (n, header.get("n_rows"), N_ROWS))
    return h.hexdigest(), header, n


def bake(commit, data_path, run_id, out_dir, require_committed=True):
    if not isinstance(run_id, str) or not re.fullmatch(RUN_ID_RE, run_id):
        raise ValueError("run id %r is not an N1 run id (%s)" % (run_id, RUN_ID_RE))
    sha = J._git("rev-parse", "--verify", "%s^{commit}" % commit).decode().strip()
    if not re.fullmatch(r"[0-9a-f]{40}", sha):
        raise RuntimeError("commit %r did not resolve to a full sha" % commit)
    wt = (ROOT / TEMPLATE_PATH).read_bytes().replace(b"\r\n", b"\n")
    if require_committed:
        template = J._blob(sha, TEMPLATE_PATH)
        if wt != template:
            raise RuntimeError("%s differs from its committed version at %s; bake only from the committed template"
                               % (TEMPLATE_PATH, sha[:12]))
    else:
        template = wt
    src = template.decode("ascii")
    fail = template_problems(src)
    lock = J._blob(sha, LOCK_PATH)
    tar = J.package_tar(sha)
    fail += package_problems(tar)
    if fail:
        raise RuntimeError("; ".join(fail))
    data_sha, head, n = check_input(data_path)
    prov = {"run_id": run_id, "git_commit": sha, "package_sha256": hashlib.sha256(tar).hexdigest(),
            "template_sha256": hashlib.sha256(template).hexdigest(), "lock_sha256": hashlib.sha256(lock).hexdigest(),
            "data_sha256": data_sha, "n_rows": n, "template_from": "commit" if require_committed else "working tree"}
    b64 = base64.b64encode(gzip.compress(tar, compresslevel=9, mtime=0)).decode("ascii")
    subs = {"__RUN_ID__": run_id, "__GIT_COMMIT__": sha, "__PACKAGE_SHA256__": prov["package_sha256"],
            "__TEMPLATE_SHA256__": prov["template_sha256"], "__LOCK_SHA256__": prov["lock_sha256"],
            "__DATA_SHA256__": data_sha, "__N_ROWS__": str(n), "__PKG_B64__": b64}
    assert set(subs) == set(PLACEHOLDERS)
    for k in PLACEHOLDERS:
        if src.count(k) != 1:
            raise RuntimeError("placeholder %s appears %d times in the template" % (k, src.count(k)))
    out = src
    for k in PLACEHOLDERS:
        out = out.replace(k, subs[k])
    left = re.findall(r"__[A-Z][A-Z0-9_]*__", out.replace(b64, ""))
    if left:
        raise RuntimeError("unsubstituted placeholders: " + ", ".join(sorted(set(left))))
    job_dir = Path(out_dir) / run_id
    job_dir.mkdir(parents=True, exist_ok=True)
    job_path = job_dir / "job.py"
    body = out.encode("ascii")
    job_path.write_bytes(body)
    (job_dir / "job.py.lock").write_bytes(lock)
    if Path(data_path).resolve() != (job_dir / DATA_NAME).resolve():
        shutil.copyfile(data_path, job_dir / DATA_NAME)
    with tempfile.TemporaryDirectory() as d:
        py_compile.compile(str(job_path), cfile=str(Path(d) / "job.pyc"), doraise=True)
    prov["job_sha256"] = hashlib.sha256(body).hexdigest()
    return job_path, prov


def main(argv):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except AttributeError:
        pass
    wt = "--working-tree" in argv
    args = [a for a in argv if a != "--working-tree"]
    if len(args) != 4:
        print("usage: python -B -I experiments/n1_heldout_judge/bake_n1_job.py COMMIT INPUT RUN_ID OUT_DIR "
              "[--working-tree]")
        return 2
    job, prov = bake(args[0], args[1], args[2], args[3], require_committed=not wt)
    print(json.dumps(dict(prov, job_path=job.name), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

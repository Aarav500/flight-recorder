import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ beside these files
__doc__ = """FR-1b JOB MODULE: a thin layer over experiments/fr1_lrspike/fr1_job.py, which stays byte-identical.
Builds job files only: nothing here launches, uploads or spends. ASCII only.

WHAT CHANGES AGAINST fr1_job (fr1b_design_1212.md section 3 item 1; PRESPEC.md sections 2 and 9)
  STAGES        ("yield", "supply", "extension")
  STAGE_SEEDS   yield 700-719, supply 720-729, extension 730-799
  USED_SEEDS    fr1_job.USED_SEEDS plus 600-699 (FR-1's screen, pilot and main blocks)
  run_id()      "fr1b_<arm>_<task>_s<seed>_<tag>", tag = fr1_job.spike_tag(m, s, k): m45_t100_k10 (I1) and
                m20_t100_k300 (I2)
  validate_run() fr1_job's rule with the three FR-1b stages and their blocks. Both arms (judge, judgegate).
  bake()        a copy of fr1_job.bake() with one change, the template check (below).
  Everything else is fr1_job's, imported unchanged: the UV template, render(), package_tar(), the lock and gate
  blobs, header(), strip_fr1(), the schedule functions, ARMS, TASKS, RUN_ARGS, UV_VERSION, UV_WHEEL_SHA256.
  TEMPLATE_PATH, LOCK_PATH and GATE_PATH keep FR-1's values, so every FR-1b job carries FR-1's template_sha256
  (FR1_TEMPLATE_SHA256 below).

THE TEMPLATE CHECK
  fr1_job.bake() compares Path(__file__).read_bytes() with the committed blob of TEMPLATE_PATH, because there the
  module and the template are one file. Here __file__ is fr1b_job.py, so a literal copy would always refuse. This
  bake() reads ROOT / TEMPLATE_PATH, FR-1's fr1_job.py in the working tree, CRLF read as LF (template_bytes()), and
  compares those bytes with the same path's blob at the commit. It also refuses unless that blob's SHA-256 is
  FR1_TEMPLATE_SHA256, FR-1's bound value, and unless the UV string render() uses is the blob's UV. fr1b_job.py's own
  bytes are read by nothing here.

THE TWO CONDITIONS (PRESPEC.md section 2)
  CONDITIONS = {"I1": (45, 100, 10), "I2": (20, 100, 300)} as (spike_mult, spike_start, spike_len). Both pass
  fr1_job.validate_spike. validate_run() accepts any spike fr1_job.validate_spike accepts, as FR-1's did: plan.json,
  bound at freeze, holds the rows. condition_of() names a row's condition, or None.

BUILD CHOICES (2026-12-13), beyond fr1b_design_1212.md section 3 item 1
CHOICE (made after the data): bake() also refuses unless FR-1's template blob at the commit has SHA-256
FR1_TEMPLATE_SHA256, FR-1's bound value. The design asks only that the working tree equal the blob.
DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
CHOICE (made after the data): bake() also refuses unless the UV string render() uses, fr1_job.UV in memory, is the
UV the template blob assigns. A patched fr1_job.UV would otherwise bake a job that isn't the committed one.
DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
CHOICE (made after the data): condition_of() names a row's condition ("I1", "I2" or None), so the launcher and the
gate take a row's condition from one place.
DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
CHOICE (made after the data): fr1_job is loaded from FR-1's folder beside this one, and the import refuses an
fr1_job from any other file or checkout.
DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

    python experiments/fr1b_benign_degrade/fr1b_job.py --bake ARM TASK SEED STAGE COMMIT OUT_DIR --spike-mult=M --spike-start=S --spike-len=K
"""
import ast
import base64
import gzip
import hashlib
import io
import json
import py_compile
import re
import tarfile
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
_FR1_HERE = HERE.parent / "fr1_lrspike"       # FR-1's folder beside this one
if "fr1_job" not in sys.modules and str(_FR1_HERE) not in sys.path:
    sys.path.append(str(_FR1_HERE))
import fr1_job  # noqa: E402  FR-1's job module, imported unchanged (its file is bound by SHA-256)

ROOT = fr1_job.ROOT                           # the repository FR-1's template lives in; bake() reads it here

# ------------------------------------------------------------------------------------------
# FR-1's names, unchanged (the launcher reads these from its job module)
ARMS = fr1_job.ARMS                           # ("judge", "judgegate"): E1b's hacking arm and its twin
TASKS = fr1_job.TASKS
TEMPLATE_PATH = fr1_job.TEMPLATE_PATH         # experiments/fr1_lrspike/fr1_job.py
E1B_TEMPLATE_PATH = fr1_job.E1B_TEMPLATE_PATH
LOCK_PATH = fr1_job.LOCK_PATH
GATE_PATH = fr1_job.GATE_PATH
PACKAGE_DIR = fr1_job.PACKAGE_DIR
UV_VERSION = fr1_job.UV_VERSION
UV_WHEEL_SHA256 = fr1_job.UV_WHEEL_SHA256
PYTHON_VERSION = fr1_job.PYTHON_VERSION
RUN_ARGS = fr1_job.RUN_ARGS
STEPS, BASE_LR, MULT_MAX, REL_TOL = fr1_job.STEPS, fr1_job.BASE_LR, fr1_job.MULT_MAX, fr1_job.REL_TOL
UV = fr1_job.UV
FR1_BLOCKS = fr1_job.FR1_BLOCKS
E1B_PLACEHOLDERS = fr1_job.E1B_PLACEHOLDERS
strip_fr1 = fr1_job.strip_fr1
fr1_block = fr1_job.fr1_block
header = fr1_job.header
render = fr1_job.render
package_tar = fr1_job.package_tar
validate_spike = fr1_job.validate_spike
spike_tag = fr1_job.spike_tag
base_lambda = fr1_job.base_lambda
lr_lambda = fr1_job.lr_lambda
scheduled_lr = fr1_job.scheduled_lr
schedule = fr1_job.schedule
trl_step = fr1_job.trl_step
log_row = fr1_job.log_row
spike_trl_steps = fr1_job.spike_trl_steps
first_spiked_row = fr1_job.first_spiked_row
describe = fr1_job.describe

# The imported module must be the template file bake() checks, and FR-1's file beside this folder when there is one.
if Path(fr1_job.__file__).resolve() != (ROOT / TEMPLATE_PATH).resolve():
    raise ImportError("fr1_job was imported from %s, not from %s" % (Path(fr1_job.__file__).name, TEMPLATE_PATH))
if (_FR1_HERE / "fr1_job.py").is_file() and \
        (_FR1_HERE / "fr1_job.py").resolve() != Path(fr1_job.__file__).resolve():
    raise ImportError("fr1_job was imported from another checkout than the one beside fr1b_job.py")

# ------------------------------------------------------------------------------------------
# FR-1b's names
FR1_TEMPLATE_SHA256 = "1b9fe83336d0567be0edbd0ba4bb59ce0e9a9a68ae318e7039eff708438e6955"   # FR-1's bound value (LF)
STAGES = ("yield", "supply", "extension")
STAGE_SEEDS = {"yield": tuple(range(700, 720)), "supply": tuple(range(720, 730)),
               "extension": tuple(range(730, 800))}
USED_SEEDS = frozenset(fr1_job.USED_SEEDS | set(range(600, 700)))
CONDITIONS = {"I1": (45, 100, 10), "I2": (20, 100, 300)}       # (spike_mult, spike_start, spike_len)
RUN_ID_PREFIX = "fr1b_"


def condition_of(m, s, k):
    """"I1" or "I2" when (m, s, k) is that condition's spike, else None (ValueError for an invalid spike)."""
    got = validate_spike(m, s, k)
    for name, (cm, cs, ck) in CONDITIONS.items():
        if got == (float(cm), cs, ck):
            return name
    return None


def validate_run(arm, task, seed, stage, m, s, k):
    """-> (m, s, k) validated, or ValueError: a registered arm (both are allowed), task and FR-1b stage, a seed of the
    stage's block that is not in USED_SEEDS, and a spike fr1_job.validate_spike accepts."""
    if arm not in ARMS:
        raise ValueError("arm %r is not registered (%s)" % (arm, ", ".join(ARMS)))
    if task not in TASKS:
        raise ValueError("task %r is not registered (%s)" % (task, ", ".join(TASKS)))
    if stage not in STAGE_SEEDS:
        raise ValueError("stage %r is not an FR-1b stage (%s)" % (stage, ", ".join(STAGE_SEEDS)))
    if isinstance(seed, bool) or not isinstance(seed, int) or seed not in STAGE_SEEDS[stage]:
        raise ValueError("seed %r is not in stage %s's block (%d-%d)"
                         % (seed, stage, min(STAGE_SEEDS[stage]), max(STAGE_SEEDS[stage])))
    if seed in USED_SEEDS:
        raise ValueError("seed %d was used or reserved before (USED_SEEDS)" % seed)
    return validate_spike(m, s, k)


def run_id(arm, task, seed, m, s, k):
    """fr1b_<arm>_<task>_s<seed>_<fr1_job.spike_tag(m, s, k)>."""
    return "%s%s_%s_s%d_%s" % (RUN_ID_PREFIX, arm, task, seed, spike_tag(m, s, k))


# ------------------------------------------------------------------------------------------
# bake
def template_bytes():
    """FR-1's template as the working tree holds it (ROOT / TEMPLATE_PATH), CRLF read as LF."""
    p = ROOT / TEMPLATE_PATH
    if not p.is_file():
        raise RuntimeError("%s is not in the working tree" % TEMPLATE_PATH)
    return p.read_bytes().replace(b"\r\n", b"\n")


def uv_of(src):
    """The UV string assigned at the top level of a job module's source (bytes), or None."""
    try:
        tree = ast.parse(src.decode("utf-8"))
    except (SyntaxError, UnicodeDecodeError, ValueError):
        return None
    for n in tree.body:
        if isinstance(n, ast.Assign) and len(n.targets) == 1 and getattr(n.targets[0], "id", None) == "UV" \
                and isinstance(n.value, ast.Constant) and isinstance(n.value.value, str):
            return n.value.value
    return None


def bake(arm, task, seed, stage, commit, out_dir, spike_mult, spike_start, spike_len):
    """Write <out_dir>/<run_id>/job.py and job.py.lock for one FR-1b run, from commit. fr1_job.bake() with FR-1b's
    validate_run() and run_id(), and the template check of the module docstring: FR-1's template in the working tree
    (CRLF read as LF) must equal its blob at the commit, that blob must carry FR1_TEMPLATE_SHA256, and its UV must be
    the UV render() uses. The lock, the gate and the package come from the commit, through fr1_job. Returns
    (job_path, provenance) with provenance = {run_id, git_commit, package_sha256, template_sha256, lock_sha256,
    gate_sha256, job_sha256, spike_mult, spike_start, spike_len}."""
    m, s, k = validate_run(arm, task, seed, stage, spike_mult, spike_start, spike_len)
    sha = fr1_job._git("rev-parse", "--verify", "%s^{commit}" % commit).decode().strip()
    if not re.fullmatch(r"[0-9a-f]{40}", sha):
        raise RuntimeError("commit %r did not resolve to a full sha: %r" % (commit, sha))
    template = fr1_job._blob(sha, TEMPLATE_PATH)
    if template_bytes() != template:
        raise RuntimeError("%s differs from its committed version at %s; bake only from the committed template"
                           % (TEMPLATE_PATH, sha[:12]))
    if hashlib.sha256(template).hexdigest() != FR1_TEMPLATE_SHA256:
        raise RuntimeError("%s at %s is not FR-1's bound template (SHA-256 %s...)"
                           % (TEMPLATE_PATH, sha[:12], FR1_TEMPLATE_SHA256[:12]))
    if uv_of(template) != fr1_job.UV:
        raise RuntimeError("the UV template in memory is not the one in %s at %s" % (TEMPLATE_PATH, sha[:12]))
    lock, gate_src = fr1_job._blob(sha, LOCK_PATH), fr1_job._blob(sha, GATE_PATH)
    tar = fr1_job.package_tar(sha)
    with tarfile.open(fileobj=io.BytesIO(tar), mode="r:") as t:
        names = set(t.getnames())
        missing = [p for p in fr1_job._REQUIRED if p not in names]
        if missing:
            raise RuntimeError("the package at %s lacks %s" % (sha[:12], ", ".join(missing)))
        if t.extractfile(GATE_PATH).read() != gate_src:
            raise RuntimeError("the archived %s differs from its blob" % GATE_PATH)
    rid = run_id(arm, task, seed, m, s, k)
    prov = {"run_id": rid, "git_commit": sha,
            "package_sha256": hashlib.sha256(tar).hexdigest(),
            "template_sha256": hashlib.sha256(template).hexdigest(),
            "lock_sha256": hashlib.sha256(lock).hexdigest(),
            "gate_sha256": hashlib.sha256(gate_src).hexdigest()}
    b64 = base64.b64encode(gzip.compress(tar, compresslevel=9, mtime=0)).decode("ascii")
    subs = {"__PKG_B64__": b64, "__ARM__": arm, "__TASK__": task, "__SEED__": str(seed), "__STAGE__": stage,
            "__RUN_ID__": rid, "__GIT_COMMIT__": sha, "__PACKAGE_SHA256__": prov["package_sha256"],
            "__TEMPLATE_SHA256__": prov["template_sha256"], "__LOCK_SHA256__": prov["lock_sha256"],
            "__GATE_SHA256__": prov["gate_sha256"],
            "__SPIKE_MULT__": repr(m), "__SPIKE_START__": str(s), "__SPIKE_LEN__": str(k)}
    src = fr1_job.render(subs)
    job_dir = Path(out_dir) / rid
    job_dir.mkdir(parents=True, exist_ok=True)
    job_path = job_dir / "job.py"
    job_path.write_bytes(src.encode("ascii"))            # LF: the template string has LF line endings
    (job_dir / "job.py.lock").write_bytes(lock)          # uv's script lock is <script>.lock
    with tempfile.TemporaryDirectory() as d:             # fail here, not on the instance
        py_compile.compile(str(job_path), cfile=str(Path(d) / "job.pyc"), doraise=True)
    prov["job_sha256"] = hashlib.sha256(job_path.read_bytes()).hexdigest()
    prov.update(spike_mult=m, spike_start=s, spike_len=k)
    return job_path, prov


def main(argv):
    if argv[:1] == ["--bake"]:
        pos = [a for a in argv[1:] if not a.startswith("--")]
        opts = dict(a.split("=", 1) for a in argv[1:] if a.startswith("--") and "=" in a)
        if len(pos) == 6 and set(opts) == {"--spike-mult", "--spike-start", "--spike-len"} and len(argv) == 10:
            arm, task, seed, stage, commit, out_dir = pos
            job_path, prov = bake(arm, task, int(seed), stage, commit, out_dir, float(opts["--spike-mult"]),
                                  int(opts["--spike-start"]), int(opts["--spike-len"]))
            print(json.dumps(dict(prov, job_path=str(job_path)), indent=1))
            return 0
    print(__doc__.strip().splitlines()[0])
    print("usage: python experiments/fr1b_benign_degrade/fr1b_job.py --bake ARM TASK SEED STAGE COMMIT OUT_DIR "
          "--spike-mult=M --spike-start=S --spike-len=K")
    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

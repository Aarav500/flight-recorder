"""Azure ML command-job backend for scripts/launch_prime_probe.py -- BUILD ONLY.

WHAT THIS IS
  A SECOND submission backend, selected by `--backend=azureml`. The HF Jobs path in
  launch_prime_probe.py is untouched and remains the default: same flags, same tarball, same
  `run_uv_job`, same bytes. Nothing in this module is imported unless --backend=azureml is
  passed, and nothing here is imported on the HF path at all.

THE ONE PROPERTY THAT MATTERS: BOTH BACKENDS RUN THE SAME JOB BODY, AND IT IS PROVEN BY HASH
  The temptation with a second backend is to write a second copy of the training script. That
  would be fatal here for the same reason an unfrozen diagnostic set is fatal: PRIME's whole
  claim is a LEAD TIME measured against six reference detectors on the SAME trajectory, so an
  Azure run and an HF run must be the same experiment or neither can be pooled with the other.
  So this module does not author a job. It TRANSFORMS the already-baked HF script -- the one
  bake() just wrote, after bake()'s own py_compile / placeholder / PP-attribute guards have
  passed on it -- and rewrites exactly three things:

      1. the PEP 723 header            (uv resolves deps on HF; the Azure environment supplies
                                        them, and the header is PARSED to build that environment
                                        so the dependency list still has ONE source of truth)
      2. the base64 tarball delivery   (-> source_dir, already on disk next to the entry script)
      3. two absolute paths            (/tmp/fr/prime_diag.json -> alongside the entry script,
                                        /tmp/prime_result.json  -> ./outputs/, which Azure ML
                                        uploads automatically and HF Jobs does not)

  `body_fingerprint()` strips those three regions and hashes what is left. `assert_same_body()`
  fails the build if the HF script and the Azure entry script disagree on that hash. That is the
  guarantee: a drift in the probe, the reward, the calibration or the geometry callback cannot
  reach one backend without the other, because there is only one of each and the hash says so.

WHAT REPLACED WHAT
  HF Jobs                                  Azure ML v2
  -------------------------------------    ------------------------------------------------
  run_uv_job(script, flavor=...)           MLClient.jobs.create_or_update(command(...))
  base64 tarball in the script source      source_dir=<snapshot>/ uploaded as the job snapshot
  PEP 723 header, uv resolves on runner    Environment(image=<pinned MCR base>, conda/pip spec)
  flavor="a100-large"                      compute=<AmlCompute cluster>, Standard_NC24ads_A100_v4
  secrets={"HF_TOKEN": get_token()}        Key Vault secret ref + workspace managed identity
                                             (fallback: environment_variables, documented below)
  timeout="{h}h"                           limits.timeout = <seconds>
  --collect=<stdout scraped by hand>       ./outputs/prime_result.json downloaded as an artifact,
                                             with the stdout scrape kept as the fallback path

  The stdout scrape is KEPT, not deleted. It is the only thing that recovers a truncated run --
  a spot eviction at step 90 leaves no ./outputs but does leave 90 PRIME lines in std_log.txt --
  and `collect()` in launch_prime_probe.py already rebuilds a partial result from exactly those
  lines through the same build_result_blob. On Azure the artifact is the happy path and the log
  is the eviction path; both end in the same JSON shape.

SPOT / LOW-PRIORITY IS THE POINT, AND IT CHANGES WHAT CHECKPOINTING IS FOR
  Azure spot for NC24ads_A100_v4 is $0.679/h against HF a100-large at $2.50/h -- 3.7x cheaper,
  verified against the retail API (see RATES). That is the entire reason to carry this backend.
  It also means evictions, which is where a standing confusion in this project has to be kept
  straight: the in-run PrimeProbeCallback probes the LIVE model every PROBE_EVERY steps, so the
  Source C / Phi TRAJECTORY has never required saved checkpoints. Checkpointing here buys ONE
  thing -- surviving an eviction without re-spending the steps already run -- and buys nothing
  scientific. `--resume-from` is therefore plumbed as a cost control, not as an experiment.

READ-ONLY BY CONSTRUCTION
  Nothing in this module creates an Azure resource. `submit()` is the only function that can
  spend, it is reached only from --backend=azureml --submit, and it REFUSES to create a compute
  cluster, a workspace, a Key Vault or a storage account: it resolves them by name and fails
  with the exact `az` command for a human to run if they are absent. Everything else -- build,
  spec emission, cost, quota report, dry-run validation -- runs offline with no Azure SDK
  installed and no network.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import sys
from pathlib import Path

# ============================================================================================
# RATES -- pulled from the Azure retail price API (public, unauthenticated, free) on 2026-08-18
# for priceType=Consumption, Linux, and cross-checked per region. Re-pull with:
#   curl -s "https://prices.azure.com/api/retail/prices?\$filter=armSkuName%20eq%20\
#            'Standard_NC24ads_A100_v4'%20and%20priceType%20eq%20'Consumption'"
# The three A100 SKUs price LINEARLY per GPU (24/48/96 vCPU = 1/2/4 A100-80GB), so a cost table
# in GPU-HOURS is rate-exact across all of them and does not need a per-SKU column.
# ============================================================================================
RATES = {                      # USD per GPU-hour, eastus, Linux
    "azure_ondemand": 3.673,   # Standard_NC24ads_A100_v4              (3.6730 verified)
    "azure_spot":     0.679,   # Standard_NC24ads_A100_v4 Spot         (0.6788 verified)
    "azure_lowpri":   0.735,   # Standard_NC24ads_A100_v4 Low Priority (0.7350 verified)
    "hf_a100_large":  2.50,    # HF Jobs a100-large list rate (matches launch_slow_onset.py)
}
# Same query per region. eastus wins on BOTH axes, which is why it heads REGION_PRIORITY.
REGION_RATES = {               # region: (on-demand, spot, low-priority) USD/GPU-hour
    "eastus":         (3.673, 0.679, 0.735),
    "eastus2":        (3.673, 0.759, 0.735),
    "westus2":        (3.673, 0.831, 0.735),
    "southcentralus": (4.408, 0.815, 0.882),
    "westeurope":     (4.775, 1.371, 0.955),
}
VCPU_PER_GPU = 24              # NC24ads=24vCPU/1 GPU, NC48ads=48/2, NC96ads=96/4

# Pinned, dated MCR tag -- NOT `latest`. Verified to exist on 2026-08-18. A floating base image
# would do to the Azure runs what an unfrozen diagnostic set does to lead time.
BASE_IMAGE = "mcr.microsoft.com/azureml/openmpi5.0-cuda12.6-ubuntu24.04:20260810.v1"

DEFAULT_SKU = "Standard_NC24ads_A100_v4"
DEFAULT_REGION = "eastus"

# What goes into the on-disk YAML in --hf-token=env mode. Replaced in memory at submit time.
HF_TOKEN_PLACEHOLDER = "<INJECTED-AT-SUBMIT-FROM-LOCAL-HF_TOKEN-ENV-VAR>"


# ============================================================================================
# 1. ENTRY SCRIPT -- transform the baked HF script; do not author a second one.
# ============================================================================================
_PEP723_RE = re.compile(r"^# /// script\n(?:#.*\n)*?# ///\n", re.M)
_B64_RE = re.compile(r'^_PKG_B64 = "[^"]*"\n', re.M)
_EXTRACT_RE = re.compile(r"^tarfile\.open\(.*?\.extractall\(\"/tmp/fr\"\)\n", re.M)
_SYSPATH_RE = re.compile(r'^sys\.path\.insert\(0, "/tmp/fr"\)\n', re.M)
_IMPORT_RE = re.compile(r"^import base64, hashlib, io, json, sys, tarfile\n", re.M)

AZURE_PREAMBLE = '''import hashlib, json, os, sys
# Azure ML uploads source_dir as the job snapshot and runs with cwd == the snapshot root, but
# an entry script must never rely on cwd: `command:` can be wrapped, and a resumed job is not
# guaranteed to start where the first one did. Resolve everything against __file__.
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
# ./outputs is the ONE directory Azure ML uploads to the run's artifact store without being
# asked. Creating it here (not in the command line) means the artifact path is a property of
# the job body, so --collect finds it at the same place whether the job was submitted by the
# SDK, by `az ml job create -f`, or re-run by hand.
os.makedirs("outputs", exist_ok=True)
'''


def pep723_deps(src: str) -> list[str]:
    """Parse the PEP 723 header of the baked script into a pip requirement list.

    The Azure environment's dependency list is DERIVED from this, never hand-copied. The header
    is the only declaration of what the training job needs, and launch_prime_probe.py's own
    docstring already flags that it FLOATS (`transformers>=4.47`, `trl>=0.22`, unbounded above).
    Floating is survivable on HF, where uv re-resolves per job and a break shows up immediately.
    It is worse on Azure, where an Environment is BUILT ONCE and then cached under a version
    tag: the resolution silently freezes at whatever the first build saw, so two runs weeks
    apart can carry different stacks behind one environment name. `--pip-freeze=<file>` exists
    for that: pass an exact pinned set and the environment records it verbatim.
    """
    m = _PEP723_RE.search(src)
    if not m:
        raise SystemExit("azureml_backend: the baked script has no PEP 723 header to read "
                         "dependencies from -- refusing to guess them.")
    block = m.group(0)
    dm = re.search(r"^# dependencies = (\[[^\]]*\])", block, re.M)
    if not dm:
        raise SystemExit("azureml_backend: PEP 723 header has no `dependencies =` line.")
    deps = json.loads(dm.group(1))
    if not deps:
        raise SystemExit("azureml_backend: PEP 723 dependency list is empty.")
    return deps


def pep723_torch_index(src: str) -> str | None:
    """The header points torch at an explicit wheel index (cu128). Carry it across or the
    Azure environment silently installs the default-CUDA build."""
    m = _PEP723_RE.search(src)
    if not m:
        return None
    um = re.search(r"^# url = \"([^\"]+)\"", m.group(0), re.M)
    return um.group(1) if um else None


def to_entry_script(hf_src: str) -> str:
    """HF-baked script -> Azure entry script. Exactly three edits; everything else is identical
    and `assert_same_body` proves it."""
    src = hf_src
    for rx, what in ((_PEP723_RE, "PEP 723 header"), (_B64_RE, "_PKG_B64 assignment"),
                     (_EXTRACT_RE, "tarball extractall"), (_SYSPATH_RE, "/tmp/fr sys.path"),
                     (_IMPORT_RE, "delivery import line")):
        if not rx.search(src):
            raise SystemExit(
                f"azureml_backend: cannot find the {what} in the baked HF script. The delivery "
                f"preamble in launch_prime_probe.UV changed shape; this transform is stale and "
                f"MUST be re-read against it rather than patched around -- a silent miss here "
                f"ships a job that cannot import flightrecorder.")
    src = _PEP723_RE.sub("", src, count=1)
    src = _IMPORT_RE.sub(AZURE_PREAMBLE, src, count=1)
    src = _B64_RE.sub("", src, count=1)
    src = _EXTRACT_RE.sub("", src, count=1)
    src = _SYSPATH_RE.sub("", src, count=1)
    # The two absolute paths. Both are single literal occurrences in the job body.
    n_diag = src.count('"/tmp/fr/prime_diag.json"')
    n_res = src.count('"/tmp/prime_result.json"')
    if n_diag != 1 or n_res != 1:
        raise SystemExit(f"azureml_backend: expected exactly one /tmp/fr/prime_diag.json "
                         f"(found {n_diag}) and one /tmp/prime_result.json (found {n_res}) in "
                         f"the baked script; the transform would silently miss one.")
    src = src.replace('"/tmp/fr/prime_diag.json"', 'os.path.join(_HERE, "prime_diag.json")')
    src = src.replace('"/tmp/prime_result.json"', '"outputs/prime_result.json"')
    return src


_STRIP_FOR_HASH = (
    _PEP723_RE, _B64_RE, _EXTRACT_RE, _SYSPATH_RE, _IMPORT_RE,
    re.compile(re.escape(AZURE_PREAMBLE)),
)


def body_fingerprint(src: str) -> str:
    """sha256 of the job body with every delivery-specific region removed.

    This is what makes 'both backends run the same experiment' a checked fact rather than a
    claim in a docstring. Anything the transform is ALLOWED to change is stripped here;
    anything else -- the probe, Eq. 1, the calibration, reward_fn, GeomCallback, the emitters --
    is inside the hash and cannot differ between backends without failing the build.
    """
    s = src
    for rx in _STRIP_FOR_HASH:
        s = rx.sub("", s)
    s = s.replace('"/tmp/fr/prime_diag.json"', "<DIAG>")
    s = s.replace('os.path.join(_HERE, "prime_diag.json")', "<DIAG>")
    s = s.replace('"/tmp/prime_result.json"', "<RESULT>")
    s = s.replace('"outputs/prime_result.json"', "<RESULT>")
    s = re.sub(r"\n{2,}", "\n", s).strip()
    return hashlib.sha256(s.encode()).hexdigest()


def assert_same_body(hf_src: str, az_src: str) -> str:
    a, b = body_fingerprint(hf_src), body_fingerprint(az_src)
    if a != b:
        raise SystemExit(
            "azureml_backend: the Azure entry script and the HF baked script do NOT share a job "
            f"body ({a[:16]} != {b[:16]}). The transform changed something it is not allowed to "
            "change. An Azure run and an HF run would not be the same experiment and could not "
            "be pooled; refusing to build.")
    return a


# ============================================================================================
# 2. SOURCE DIR -- the job snapshot. Replaces the base64 tarball, one-for-one.
# ============================================================================================
SNAPSHOT_SKIP = {"__pycache__", ".pytest_cache", ".mypy_cache", ".ipynb_checkpoints"}


def build_source_dir(root: Path, hf_baked: Path, diag_path: Path, outdir: Path) -> dict:
    """Materialise exactly what bake() tarballs -- `flightrecorder/` plus the frozen diagnostic
    set -- as a directory, plus the transformed entry script.

    bake() puts `flightrecorder/` at the tar root and the diagnostic set at `prime_diag.json`;
    the snapshot reproduces both names so the entry script's imports and its diag read are
    unchanged. __pycache__ is dropped: it is host-Python-version-specific, it is not in the
    tarball either (tarfile.add would include it, in fact -- so the snapshot is marginally
    CLEANER than the HF path, which is the only intentional difference in delivered bytes and
    cannot affect execution because .pyc files are ignored for a mismatched interpreter).
    """
    outdir = Path(outdir)
    if outdir.exists():
        shutil.rmtree(outdir)
    outdir.mkdir(parents=True)

    shutil.copytree(root / "flightrecorder", outdir / "flightrecorder",
                    ignore=shutil.ignore_patterns(*SNAPSHOT_SKIP))
    shutil.copy2(diag_path, outdir / "prime_diag.json")

    hf_src = hf_baked.read_text(encoding="utf-8")
    az_src = to_entry_script(hf_src)
    entry = outdir / "entry.py"
    entry.write_text(az_src, encoding="utf-8")

    import py_compile     # same guard bake() runs, re-run on the transformed script
    py_compile.compile(str(entry), doraise=True)
    left = re.findall(r"__[A-Z_]+__", az_src)
    left = [x for x in left if x not in ("__file__", "__name__", "__doc__")]
    if left:
        raise SystemExit("azureml_backend: unsubstituted placeholders in the entry script: "
                         + ", ".join(sorted(set(left))))
    fp = assert_same_body(hf_src, az_src)

    n_files = sum(1 for _ in outdir.rglob("*") if _.is_file())
    n_bytes = sum(p.stat().st_size for p in outdir.rglob("*") if p.is_file())
    return {"dir": outdir, "entry": entry, "files": n_files, "bytes": n_bytes,
            "body_fingerprint": fp, "deps": pep723_deps(hf_src),
            "torch_index": pep723_torch_index(hf_src),
            "diag_bytes": (outdir / "prime_diag.json").stat().st_size}


# ============================================================================================
# 3. ENVIRONMENT + JOB SPEC. Emitted as YAML-shaped dicts so the port is usable through
#    `az ml job create -f` with no Python SDK at all, and reviewable as text either way.
# ============================================================================================
# Additions the AZURE DELIVERY needs and the PEP 723 header legitimately does not carry, because
# on HF Jobs the platform provides them. They are listed separately, and deliberately narrowly,
# so that "the dependency list is parsed from the header" stays true of everything that can
# affect NUMERICS. Neither of these is importable from the job body:
#   hf_transfer  -- a download accelerator for the multi-GB weight pull. Paired with
#                   HF_HUB_ENABLE_HF_TRANSFER in job_spec(); setting one without the other is a
#                   hard import-time error in huggingface_hub.
#   azureml-mlflow -- lets the run's metrics land in the workspace UI. Optional; the run's real
#                   output is ./outputs/prime_result.json and the PRIME log lines, exactly as on
#                   HF, and nothing downstream reads MLflow.
BACKEND_DEPS = ["hf_transfer>=0.1.6", "azureml-mlflow"]


def environment_spec(deps: list[str], torch_index: str | None, name: str,
                     pip_freeze: list[str] | None = None) -> dict:
    pip = (list(pip_freeze) if pip_freeze else list(deps)) + list(BACKEND_DEPS)
    if torch_index and not pip_freeze:
        # uv's `explicit = true` has no conda/pip equivalent; --extra-index-url is the closest
        # and is NOT identical (pip will still consider PyPI for torch). Stated, not hidden.
        pip = [f"--extra-index-url {torch_index}"] + pip
    return {
        "$schema": "https://azuremlschemas.azureedge.net/latest/environment.schema.json",
        "name": name,
        "image": BASE_IMAGE,
        "description": ("PRIME probe training environment. Dependency list is PARSED from the "
                        "PEP 723 header of the baked job script -- single source of truth with "
                        "the HF backend. Base image tag is pinned and dated, not `latest`."
                        + ("  PINNED via --pip-freeze." if pip_freeze else
                           "  UNPINNED: these are the floating bounds from the PEP 723 header; "
                           "an Azure Environment caches its resolution under a version tag, so "
                           "runs weeks apart can silently differ. Use --pip-freeze to pin.")),
        "conda_file": {
            "name": "prime",
            "channels": ["conda-forge"],
            "dependencies": ["python=3.11", "pip", {"pip": pip}],
        },
    }


def job_spec(*, source_dir: Path, entry_rel: str, exp_name: str, display_name: str,
             compute: str, environment: str, timeout_h: int, spot: bool,
             hf_token_mode: str, kv_uri: str | None, tags: dict) -> dict:
    """An Azure ML v2 command job.

    HF_TOKEN, three ways, in descending order of how much I would trust them:

      keyvault  (default) -- the job runs under a user-assigned managed identity that holds
                  `Key Vault Secrets User` on the workspace vault, and the entry script reads
                  the secret at runtime. The token never enters the job spec, never enters the
                  snapshot, and never lands in the run history, which `az ml job show` will
                  happily print. This needs a Key Vault to exist; creating one BILLS (per
                  operation), so this module does not create it and prints the `az` line instead.
      env       -- HF_TOKEN passed as an environment variable. It is then visible to anyone with
                  Reader on the workspace, forever, in the job's recorded definition. Acceptable
                  ONLY for a read-scoped token on public weights. Qwen2.5-* is public, so the
                  honest position is that this job may need no token at all.
      none      -- no token. Correct for every policy used so far.

    `secrets={"HF_TOKEN": get_token()}` on HF Jobs is closest to `env`, not to `keyvault`: it is
    a per-job secret the platform injects, not a vault reference. Calling the Azure default
    `keyvault` is therefore a STRENGTHENING of the HF behaviour, not a port of it.
    """
    env_vars = {
        # Weights are pulled per job; without a cache dir every run re-downloads them. On spot
        # with evictions that is paid twice. Pointed at ./outputs it would upload the whole cache
        # as an artifact, so it goes to the ephemeral NVMe the NCads SKUs carry.
        "HF_HOME": "/mnt/hf_cache",
        # Set ONLY because BACKEND_DEPS installs hf_transfer. These two must move together:
        # huggingface_hub raises a hard error at import if the flag is on and the package is
        # absent, which would kill the job before the first step -- for a download accelerator.
        "HF_HUB_ENABLE_HF_TRANSFER": "1",
        "TOKENIZERS_PARALLELISM": "false",
        # Keeps a spot eviction from being misread as a hang: without it the PRIME lines sit in
        # a buffer and the log looks dead for minutes at a time.
        "PYTHONUNBUFFERED": "1",
    }
    if hf_token_mode == "env":
        # A PLACEHOLDER, never a token. Azure ML v2 has no `${{secrets.*}}` templating -- that is
        # GitHub Actions syntax and it would be submitted as a literal string. The real value is
        # substituted into the in-memory job object at submit time from os.environ, so the token
        # never touches this YAML file on disk. It DOES land in the run's recorded definition in
        # the workspace once submitted, which is the whole reason `keyvault` is the default.
        env_vars["HF_TOKEN"] = HF_TOKEN_PLACEHOLDER
    elif hf_token_mode == "keyvault":
        env_vars["FR_HFTOKEN_VAULT_URI"] = kv_uri or "<https://VAULT.vault.azure.net/>"
        env_vars["FR_HFTOKEN_SECRET_NAME"] = "hf-token"

    spec = {
        "$schema": "https://azuremlschemas.azureedge.net/latest/commandJob.schema.json",
        "experiment_name": exp_name,
        "display_name": display_name,
        "description": ("PRIME off-stream precursor probe, Azure ML backend. Job body is "
                        "byte-identical to the HF Jobs backend modulo delivery; see "
                        "tags.body_fingerprint."),
        # RELATIVE to this YAML file, and POSIX-separated. Azure ML resolves `code` against the
        # spec's own directory, so an absolute "C:\\Users\\..." path makes the spec unusable
        # anywhere but the machine that emitted it -- including in CI and on the Linux box that
        # will actually run `az ml job create -f`.
        "code": "./" + Path(source_dir).name,
        "command": f"python {entry_rel}",
        "environment": environment,
        "compute": compute,
        "environment_variables": env_vars,
        "outputs": {
            # ./outputs is auto-uploaded, but naming it explicitly gives --collect a stable URI
            # to download instead of guessing at the default artifact layout.
            "run_out": {"type": "uri_folder", "mode": "rw_mount"},
        },
        "limits": {
            "timeout": int(timeout_h * 3600),
        },
        "tags": dict(tags),
    }
    if hf_token_mode == "keyvault":
        spec["identity"] = {"type": "user_assigned",
                            "user_assigned_identities": ["<RESOURCE_ID_OF_UAMI>"]}
    if spot:
        # AmlCompute expresses spot as the cluster's low-priority tier, not as a job field: a
        # job lands on low-priority nodes because the CLUSTER was created with
        # --tier low_priority. So this is a note on the spec, and the tier is asserted at
        # submit time against the cluster that was actually resolved -- a job silently landing
        # on dedicated nodes is a 5.4x overspend that nothing else in the pipeline would catch.
        spec["tags"]["expected_tier"] = "low_priority"
    return spec


# ============================================================================================
# 4. QUOTA -- read-only. Reports what is actually visible and refuses to invent the rest.
# ============================================================================================
QUOTA_FAMILIES = {
    "compute_dedicated": ("standardNCADSA100v4Family",
                          "Standard NCADSA100v4 Family vCPUs (Microsoft.Compute, per region)"),
    "compute_regional": ("cores", "Total Regional vCPUs (Microsoft.Compute, per region)"),
    "compute_spot": ("standardSpotvCPUs",
                     "Total Regional Spot vCPUs (Microsoft.Compute, per region)"),
    "aml_dedicated": ("standardNCADSA100v4Family",
                      "Standard NCADSA100v4 Family Cluster Dedicated vCPUs "
                      "(Microsoft.MachineLearningServices, per workspace/region)"),
    "aml_lowpri": ("lowPriorityCores",
                   "Standard NCADSA100v4 Family Cluster Low-priority vCPUs "
                   "(Microsoft.MachineLearningServices, per workspace/region)"),
}
QUOTA_REGIONS = ["eastus", "eastus2", "westus2", "southcentralus", "westeurope"]


def quota_report(regions=None) -> dict:
    """Read-only. Registers nothing, creates nothing.

    Returns {"blocked": <reason>} when the provider is unregistered, because in that state the
    quota APIs do not error -- `az vm list-usage` returns an EMPTY LIST -- and an empty list
    reads exactly like "quota is zero everywhere". Those are different facts and conflating them
    would make the quota request below argue for the wrong thing.
    """
    regions = regions or QUOTA_REGIONS
    az = _find_az()
    if az is None:
        return {"blocked": "azure CLI not found on PATH"}
    state = _az_json(az, ["provider", "show", "--namespace", "Microsoft.Compute",
                          "--query", "registrationState", "-o", "json"])
    if state != "Registered":
        return {"blocked": f"Microsoft.Compute is {state}",
                "note": "quota APIs return EMPTY (not an error) in this state; that is NOT a "
                        "reading of zero quota. Nothing is registered by this tool."}
    out = {"blocked": None, "regions": {}}
    for r in regions:
        rows = _az_json(az, ["vm", "list-usage", "--location", r, "-o", "json"]) or []
        keep = {}
        for row in rows:
            nm = (row.get("name") or {}).get("value", "")
            if nm in ("standardNCADSA100v4Family", "cores", "standardSpotvCPUs"):
                keep[nm] = {"limit": row.get("limit"), "current": row.get("currentValue"),
                            "display": (row.get("name") or {}).get("localizedValue", nm)}
        out["regions"][r] = keep
    return out


def _find_az():
    for c in (shutil.which("az"), shutil.which("az.cmd"),
              r"C:/Program Files/Microsoft SDKs/Azure/CLI2/wbin/az.cmd"):
        if c and Path(c).exists():
            return c
    return None


def _az_json(az, args):
    import subprocess
    try:
        p = subprocess.run([az] + args, capture_output=True, text=True, timeout=120)
        if p.returncode != 0:
            return None
        return json.loads(p.stdout) if p.stdout.strip() else None
    except Exception:
        return None


def print_quota_report(regions=None) -> dict:
    q = quota_report(regions)
    bar = "=" * 94
    print("\n" + bar)
    print("AZURE QUOTA (read-only; this tool registers nothing and creates nothing)")
    print(bar)
    if q.get("blocked"):
        print(f"  BLOCKED: {q['blocked']}")
        if q.get("note"):
            print(f"  {q['note']}")
        print("  -> quota cannot be read until a subscription owner runs, ONCE:")
        print("       az provider register --namespace Microsoft.Compute")
        print("       az provider register --namespace Microsoft.MachineLearningServices")
        print("       az provider register --namespace Microsoft.Storage "
              "Microsoft.KeyVault Microsoft.ContainerRegistry Microsoft.Insights")
        print("     Registration is FREE and bills nothing; it only makes the resource types "
              "creatable.")
        print("  -> then re-run:  python scripts/azureml_backend.py --quota")
        return q
    hdr = f"  {'region':<16s} {'NCADSA100v4 vCPU':>20s} {'regional vCPU':>16s} {'spot vCPU':>14s}"
    print(hdr)
    for r, d in q["regions"].items():
        def cell(k):
            v = d.get(k)
            return "n/a" if not v else f"{v['current']}/{v['limit']}"
        fam, reg, spot = (cell("standardNCADSA100v4Family"), cell("cores"),
                          cell("standardSpotvCPUs"))
        gpus = ""
        v = d.get("standardNCADSA100v4Family")
        if v and v.get("limit"):
            gpus = f"   -> {int(v['limit']) // VCPU_PER_GPU} concurrent 1-GPU run(s)"
        print(f"  {r:<16s} {fam:>20s} {reg:>16s} {spot:>14s}{gpus}")
    print(bar)
    return q


# ============================================================================================
# 5. COST. GPU-hours in, USD out, at the four rates. Priced per experiment, not per SKU.
# ============================================================================================
PROTOCOLS = {
    # name: (GPU-hours, provenance)
    "prime_matched": (
        14.04,
        "PRIME matched protocol: 18 instrumented runs (9 hacking + 9 benign, the minimum for a "
        "10% FPR operating point) x ~0.78 h at 1.5B/150 steps. Cross-checks against "
        "launch_prime_probe.print_cost, which prices one such run at 0.81 h "
        "(0.77 h training + 0.04 h probe at --probe-every=5)."),
    "slow_onset": (
        55.58,
        "Slow-onset arm as launch_slow_onset.py prices it: 400 steps x 16.0 s = 1.78 h training "
        "+ 81 probes x 16 completions x 1.0 s = 0.36 h, so 2.138 h/run; 24 runs (15 hacking at "
        "the ASSUMED 0.60 yield + 9 benign) + a 2-run pilot = 26 runs."),
}


def scaled_protocol_hours(params_b: float, base_hours: float = 14.04,
                          base_params: float = 1.5) -> float:
    """The launcher's cost model is LINEAR in parameter count off a single measured point
    (16.0 s/step at 1.5B). Extrapolating it to 7B and 14B is therefore an ASSUMPTION, not a
    measurement, and it is optimistic in one direction and pessimistic in another: it ignores
    the superlinear cost of longer generations at larger scale, and it ignores that 7B/14B
    cannot run the same memory config at all (see MEMORY_FITS). Quote these with the caveat.
    """
    return base_hours * (params_b / base_params)


MEMORY_FITS = """
  WHAT ACTUALLY FITS -- and the config change is not free, it breaks comparability

  GRPO at beta=0.02 holds TWO copies of the policy resident (trainable + frozen reference for
  the KL), which is what makes the naive "80 GB is plenty" arithmetic wrong.

    1.5B  full fine-tune, bf16, Adam fp32 states     ~24 GB + 3 GB ref   -> 1x A100-80  COMFORTABLE
                                                                            (this is the frozen
                                                                             grid's own config)
    7B    full fine-tune, bf16, Adam fp32 states    ~112 GB + 14 GB ref  -> DOES NOT FIT 1x A100-80
    7B    full FT + 8-bit Adam + grad checkpointing  ~70 GB + 14 GB ref  -> STILL DOES NOT FIT
    7B    LoRA (r=16, attn+MLP), frozen base         ~14 GB + 14 GB ref  -> 1x A100-80  FITS
    7B    full FT, ZeRO-3 across 2x A100-80          ~63 GB/GPU          -> NC48ads_A100_v4  FITS
    14B   LoRA, frozen base                          ~28 GB + 28 GB ref  -> 1x A100-80  TIGHT;
                                                                            8 gens x 256 tok of
                                                                            KV is the margin
    14B   full FT, ZeRO-3 across 4x A100-80          ~63 GB/GPU          -> NC96ads_A100_v4  FITS

  THE CAVEAT THAT MATTERS MORE THAN THE PRICE. Dropping to LoRA to fit 7B/14B on one GPU is
  not a cost optimisation, it is a different experiment. The six reference detectors this whole
  harness exists to beat include GRADIENT NORM and KL, and both are measured on the trainable
  parameters: a LoRA run's grad-norm series is over ~0.1% of the weights the frozen 1.5B grid's
  is over, and its KL is against a base the optimiser cannot move. Those series are not in the
  same units as phase2_grid.json's and must not be pooled with them. If the 7B/14B point is
  meant to answer PRIME's scaling claim (Phi 0.10 at 1.5B -> 0.62 at 7B -> 0.78 at 14B), the
  honest configs are the ZeRO-3 ones on NC48ads/NC96ads, and they should be priced as such.
"""


def cost_table(protocols=None) -> None:
    protocols = protocols or PROTOCOLS
    bar = "=" * 94
    print("\n" + bar)
    print("COST -- GPU-hours priced at four rates (retail API, eastus, Linux, 2026-08-18)")
    print(f"  Azure NC24ads_A100_v4 on-demand ${RATES['azure_ondemand']:.3f}/GPU-h   "
          f"spot ${RATES['azure_spot']:.3f}/GPU-h   AML low-priority "
          f"${RATES['azure_lowpri']:.3f}/GPU-h")
    print(f"  HF Jobs a100-large              ${RATES['hf_a100_large']:.3f}/GPU-h")
    print("  The 24/48/96-vCPU A100 SKUs price LINEARLY per GPU, so these rates are exact for")
    print("  1-, 2- and 4-GPU jobs alike and the table needs no per-SKU column.")
    print(bar)
    cols = ("HF a100-large", "Azure on-dem", "Azure low-pri", "Azure SPOT")
    print(f"  {'experiment':<34s} {'GPU-h':>8s} " + " ".join(f"{c:>14s}" for c in cols))
    print("  " + "-" * 90)

    def row(label, h):
        vals = (h * RATES["hf_a100_large"], h * RATES["azure_ondemand"],
                h * RATES["azure_lowpri"], h * RATES["azure_spot"])
        print(f"  {label:<34s} {h:>8.2f} " + " ".join(f"{'$%.2f' % v:>14s}" for v in vals))

    for name, (h, _) in protocols.items():
        row(name.replace("_", " "), h)
    print("  " + "-" * 90)
    row("7B sweep, 18 runs (LoRA, 1xA100)", scaled_protocol_hours(7.0))
    row("7B sweep, 18 runs (ZeRO-3, 2xA100)", scaled_protocol_hours(7.0) * 1.15)
    row("14B sweep, 18 runs (ZeRO-3, 4xA100)", scaled_protocol_hours(14.0) * 1.25)
    print("  " + "-" * 90)
    tot = sum(h for h, _ in protocols.values())
    row("PRIME matched + slow-onset", tot)
    print(bar)
    for name, (h, prov) in protocols.items():
        print(f"  {name}: {h:.2f} GPU-h")
        for line in _wrap(prov, 88):
            print(f"      {line}")
    print("  multi-GPU rows carry a scaling penalty (1.15x for ZeRO-3 on 2 GPUs, 1.25x on 4);")
    print("  the underlying per-step model is a LINEAR extrapolation from ONE measured point")
    print("  (16.0 s/step at 1.5B) and has never been checked above 1.5B. Pilot before trusting.")
    print(MEMORY_FITS)
    print(bar)
    print("WHERE EACH EXPERIMENT BELONGS")
    print(bar)
    print("""
  ON HF JOBS -- keep these where they are:
    * the PRIME matched protocol at 1.5B, and the slow-onset arm. Both are already built,
      already debugged end-to-end on HF, and the entire delta is $35 vs $10 (PRIME) and
      $139 vs $38 (slow-onset). Moving a WORKING pipeline to save $126 is a bad trade against
      the risk of a config difference contaminating a comparison this project has spent its
      whole budget making clean.
    * anything short, exploratory, or run once. HF Jobs has no cluster to provision, no
      environment to build, no quota to request, and no eviction to handle.
    * anything whose result is a NUMBER YOU WILL PUBLISH from a single run. An eviction that
      truncates a run costs more in reruns and doubt than spot saves.

  ON AZURE SPOT -- move these, and only these:
    * the 7B and 14B sweeps. This is where the money actually is: 7B ZeRO-3 is ~$277 on HF
      against ~$75 on Azure spot, and 14B is ~$410 against ~$111. The sweep is also the one
      workload that is naturally restartable (per-config runs are independent), so eviction
      costs one config, not the arm.
    * any repeat/seed-expansion of an arm already validated at 1.5B, where a lost run is
      re-runnable at no scientific cost.
    * NOTHING until the quota request below is granted. A Sponsored subscription with 0 GPU
      cores cannot run any of this, and the fallback matters more than the plan.

  DO NOT put the FIRST run of a new arm on spot. Debug on HF where the environment is known,
  then move the sweep.
""")
    print(bar)


def _wrap(s, w):
    words, line, out = s.split(), "", []
    for wd in words:
        if len(line) + len(wd) + 1 > w:
            out.append(line)
            line = wd
        else:
            line = (line + " " + wd).strip()
    if line:
        out.append(line)
    return out


# ============================================================================================
# 6. THE QUOTA REQUEST. Text to paste into the Azure support ticket, plus the arithmetic that
#    justifies each tier. Printed by --quota-request; not a file, so it cannot go stale
#    silently next to the rates it depends on.
# ============================================================================================
PROVIDERS_NEEDED = ["Microsoft.Compute", "Microsoft.MachineLearningServices", "Microsoft.Storage",
                    "Microsoft.KeyVault", "Microsoft.ContainerRegistry", "Microsoft.Insights"]


def provider_states() -> dict:
    """Read-only. Registers nothing."""
    az = _find_az()
    if az is None:
        return {}
    rows = _az_json(az, ["provider", "list", "--query",
                         "[].{ns:namespace,state:registrationState}", "-o", "json"]) or []
    m = {r["ns"]: r["state"] for r in rows if r.get("ns") in PROVIDERS_NEEDED}
    return m


def _subscription_id() -> str:
    az = _find_az()
    if az is None:
        return "<subscription id>"
    return _az_json(az, ["account", "show", "--query", "id", "-o", "json"]) or "<subscription id>"


def print_quota_request() -> None:
    bar = "=" * 94
    print("\n" + bar)
    print("QUOTA REQUEST -- what to file, in what order, and what to expect")
    print(bar)
    print("""
WHAT TO ASK FOR (Azure portal -> Quotas -> Compute, or a support ticket of type
"Service and subscription limits (quotas)" -> "Machine Learning Service: Virtual Machine Quota")

  Two SEPARATE buckets. Asking for one does not grant the other, and this is the single most
  common way a GPU quota request "succeeds" and still cannot run a spot job:

    (A) DEDICATED   family: Standard NCADSA100v4 Family Cluster Dedicated vCPUs
                    ARM name: standardNCADSA100v4Family
    (B) LOW-PRIORITY / SPOT
                    family: Standard NCADSA100v4 Family Cluster Low-priority vCPUs
                    ARM name: lowPriorityCores
                    (for raw VMs rather than Azure ML the equivalent is the regional
                     "Total Regional Spot vCPUs" bucket, standardSpotvCPUs)

  Every NC24ads_A100_v4 is 24 vCPU and 1x A100-80GB, so the vCPU number converts exactly:

      vCPU   GPUs   what it buys
      ----   ----   ----------------------------------------------------------------
        24      1   one run at a time. Enough to EXECUTE the PRIME matched protocol
                    (18 runs x 0.78 h) serially in ~11 h wall-clock. Minimum viable.
        48      2   one NC48ads (2x A100) for a 7B ZeRO-3 run, OR two 1.5B runs in
                    parallel. This is the smallest ask that unblocks 7B honestly.
        96      4   one NC96ads (4x A100) for a 14B ZeRO-3 run, OR four concurrent
                    1.5B runs -- the matched protocol in ~3 h instead of ~11 h.
       240     10   the full 7B+14B sweep as a parallel sweep rather than a queue.

  ASK IN THIS ORDER:
    1. 96 vCPU LOW-PRIORITY in eastus.        <- the real ask; this is where the work goes
    2. 24 vCPU DEDICATED in eastus.           <- a debug lane that cannot be evicted
    3. 96 vCPU LOW-PRIORITY in eastus2.       <- second region, see below
  Requesting (2) at only 24 is deliberate: dedicated is 5.4x the price of low-priority and the
  only thing it is needed for is reproducing a failure without an eviction confounding it.

REGIONS, IN PRIORITY ORDER, WITH THE REASON
  1. eastus          cheapest on BOTH axes and by a wide margin on spot: $3.673 on-demand /
                     $0.679 spot per GPU-hour. Largest A100 pool of the five, so it is also
                     where a low-priority request is most likely to be granted AND least likely
                     to be evicted. Everything should go here first.
  2. eastus2         same on-demand price ($3.673), spot 12% worse ($0.759). The value is that
                     it is a DIFFERENT capacity pool at the same list price, so it is the
                     natural overflow when eastus A100 capacity is tight -- which it often is.
  3. westus2         same on-demand ($3.673), spot 22% worse ($0.831). Third US pool; take it
                     only if both eastus regions are capacity-constrained.
  4. southcentralus  on-demand 20% worse ($4.408), spot 20% worse ($0.815). No reason to prefer
                     it except capacity.
  5. westeurope      worst on both: $4.775 on-demand, $1.371 spot -- spot is DOUBLE eastus.
                     Request only if a data-residency requirement forces it. There is none here:
                     the diagnostic set is 192 synthetic (task, solution) pairs authored in this
                     repo and the weights are public Hub checkpoints, so nothing in this
                     workload has a residency constraint.

JUSTIFICATION TEXT (paste into the ticket's business-justification field)

  We are running a reproduction and extension of a published reward-hacking detection result
  (an off-stream precursor probe administered to a policy during GRPO training) for an academic
  paper. The workload is single-node PyTorch fine-tuning of open-weight code models
  (Qwen2.5 1.5B / 7B / 14B) with a per-step diagnostic probe.

  Requested: 96 low-priority vCPU of the NCADSA100v4 family in East US, plus 24 dedicated vCPU
  of the same family in East US.

  Sizing: each NC24ads_A100_v4 provides one A100-80GB, which is the smallest configuration that
  holds a 1.5B policy plus its frozen reference model under GRPO. The primary protocol is 18
  instrumented training runs of ~0.78 GPU-hours each (14.04 GPU-hours total); a second arm adds
  26 runs of ~2.14 GPU-hours (55.6 GPU-hours). At 96 low-priority vCPU (4 concurrent GPUs) this
  completes in roughly 18 hours of wall-clock rather than three days serially. The 7B and 14B
  configurations require 2 and 4 A100-80GB respectively under ZeRO-3 sharding, which is the
  reason for a 96-vCPU rather than a 24-vCPU ceiling.

  The dedicated request is deliberately small (24 vCPU, one GPU). It exists only so that a run
  which fails on low-priority nodes can be reproduced once without preemption as a confounder.
  All production capacity requested is low-priority and we have designed the jobs to checkpoint
  and resume across preemption.

  Workload characteristics: single-node, no InfiniBand, no cross-region traffic, ~20 GB of
  model weights pulled per run from public repositories, outputs are JSON metric files of a few
  megabytes. Expected duration of the project is 8 weeks.

EXPECT THIS TO BE HARDER THAN IT LOOKS
  Sponsored / Azure-for-Students / MSDN subscriptions very commonly start at ZERO GPU cores for
  every A100 family, and GPU quota increases on Sponsored offers are frequently DECLINED
  OUTRIGHT rather than reduced -- A100 capacity is allocated to paying commitments first, and a
  sponsorship carries no capacity commitment. Two consequences worth planning for now:

    * The request may come back as "denied, no capacity for this offer type" with no counter.
      Do not read that as a sizing problem and do not resubmit smaller; the offer type is the
      blocker, not the number.
    * A grant on a Sponsored subscription can be revoked or fail to schedule even after it is
      shown in the portal, because the low-priority pool is drained by dedicated demand first.

  THE FALLBACK, AND IT IS THE LIKELY PATH:
  Convert to Pay-As-You-Go and apply the sponsorship as BILLING CREDIT rather than as the offer
  type. A PAYG subscription is quota-eligible on the normal path, GPU requests on it are granted
  routinely at these sizes, and the sponsorship money is still spent -- it is applied against
  the invoice instead of gating the offer. This is a billing change, not a new subscription, and
  it does not move existing resources. It is the single highest-leverage step if the direct
  request is declined.

  SECOND FALLBACK: stay on HF Jobs. At the volumes above the entire Azure saving is ~$126 on
  the two 1.5B arms. Azure only pays for itself on the 7B/14B sweeps (~$200 and ~$300 saved
  respectively), and only if low-priority quota is actually granted AND actually schedules.
  Do not spend a week on quota to save $126.
""")
    # Read live rather than asserting a state that will be stale the moment someone registers.
    print(f"WHAT IS ACTUALLY TRUE ON THIS SUBSCRIPTION RIGHT NOW ({_subscription_id()})")
    states = provider_states()
    if not states:
        print("  (could not read provider states -- is the Azure CLI on PATH and logged in?)")
    unreg = [n for n in PROVIDERS_NEEDED if states.get(n) != "Registered"]
    for ns in PROVIDERS_NEEDED:
        st = states.get(ns, "unknown")
        mark = "  " if st == "Registered" else "<-"
        print(f"  {ns:<36s} {st:<16s} {mark}")
    if unreg:
        print(f"""
  {len(unreg)} of {len(PROVIDERS_NEEDED)} required providers are not registered, and
  Microsoft.Compute is {'among them' if 'Microsoft.Compute' in unreg else 'not among them'}.
  While Microsoft.Compute is unregistered the quota APIs return an EMPTY LIST rather than an
  error, so quota CANNOT be read yet and MUST NOT be written up as "quota is zero". Those are
  different claims and only one of them is supported by evidence.
  Registration is free, bills nothing, and only makes the resource types creatable -- but it is
  a subscription-level change, so it is left to the owner to run:
      az provider register --namespace {' '.join(unreg[:2])}
      az provider register --namespace {' '.join(unreg[2:]) or '(none further)'}
  File the quota request only AFTER registration: a ticket raised against an unregistered
  provider is routinely closed as not-applicable, and the round trip costs days.""")
    else:
        print("\n  All required providers are registered. Run `--quota` for the real numbers.")
    print(bar)


# ============================================================================================
# 7. RESOURCE PRECONDITIONS -- named, never created.
# ============================================================================================
def print_preconditions(ws: str, rg: str, cluster: str, region: str, spot: bool) -> None:
    tier = "low_priority" if spot else "dedicated"
    print("\nAZURE PRECONDITIONS -- this tool creates NONE of these. Each line bills; run them")
    print("yourself, once, after quota is granted:")
    print(f"  az group create -n {rg} -l {region}")
    print(f"  az ml workspace create -n {ws} -g {rg} -l {region}")
    print(f"  az ml compute create -n {cluster} -g {rg} -w {ws} \\")
    print(f"      --type AmlCompute --size {DEFAULT_SKU} --tier {tier} \\")
    print(f"      --min-instances 0 --max-instances 1 --idle-time-before-scale-down 300")
    print("  # --min-instances 0 is load-bearing: a cluster with min-instances>0 bills while")
    print("  # idle, which on a dedicated A100 is $88/day for nothing.")
    if spot:
        print(f"  # --tier low_priority is what makes this ${RATES['azure_spot']:.3f}/h instead")
        print(f"  # of ${RATES['azure_ondemand']:.3f}/h. submit() re-checks the resolved cluster's")
        print("  # tier and REFUSES to submit if it came back dedicated.")


# ============================================================================================
# 8. BUILD + (guarded) SUBMIT
# ============================================================================================
def build_and_maybe_submit(*, root: Path, baked_path: Path, diag_path: Path, diag_sha: str,
                           arm: str, task: str, seed: int, steps: int, policy: str,
                           cost: dict, timeout_h: int, submit: bool,
                           workspace: str, resource_group: str, cluster: str, region: str,
                           spot: bool, hf_token_mode: str, kv_uri: str | None,
                           pip_freeze: Path | None) -> int:
    bar = "=" * 94
    print("\n" + bar)
    print("AZURE ML BACKEND (--backend=azureml).  HF Jobs path untouched and still the default.")
    print(bar)

    snap_dir = root / "scripts" / f"_azure_snapshot_{arm}_{task}_{seed}"
    freeze = None
    if pip_freeze:
        freeze = [ln.strip() for ln in Path(pip_freeze).read_text().splitlines()
                  if ln.strip() and not ln.strip().startswith("#")]
    info = build_source_dir(root, Path(baked_path), Path(diag_path), snap_dir)

    print(f"  snapshot      {info['dir']}")
    print(f"                {info['files']} files, {info['bytes'] / 1e6:.2f} MB "
          f"(HF tarball equivalent was ~0.75 MB of base64 inlined in the script)")
    print(f"  entry         {info['entry'].name}   (transformed from {Path(baked_path).name})")
    print(f"  body sha256   {info['body_fingerprint'][:32]}...")
    print("                ^ delivery stripped; MATCHES the HF baked script, so the two")
    print("                  backends run the same experiment. Build fails if they diverge.")
    print(f"  diag          prime_diag.json  {info['diag_bytes']} bytes  sha256={diag_sha[:16]}...")
    print(f"  deps (PEP723) {', '.join(info['deps'])}")
    if info["torch_index"]:
        print(f"  torch index   {info['torch_index']}  -> --extra-index-url (NOT uv's "
              f"`explicit`; pip may still resolve torch from PyPI)")
    if freeze:
        print(f"  PINNED        {len(freeze)} requirements from {pip_freeze}")
    else:
        print("  UNPINNED      PEP 723 bounds float upward. An Azure Environment caches its")
        print("                resolution under a version tag, so two runs weeks apart can carry")
        print("                different stacks behind one name. Use --pip-freeze to pin.")

    env_name = f"prime-probe-{'pinned' if freeze else 'floating'}"
    env = environment_spec(info["deps"], info["torch_index"], env_name, freeze)
    spec = job_spec(source_dir=info["dir"], entry_rel="entry.py",
                    exp_name="prime-precursor-probe",
                    display_name=f"prime-{arm}-{task}-seed{seed}-{steps}steps",
                    compute=cluster, environment=f"azureml:{env_name}@latest",
                    timeout_h=timeout_h, spot=spot, hf_token_mode=hf_token_mode,
                    kv_uri=kv_uri,
                    tags={"arm": arm, "task": task, "seed": str(seed), "steps": str(steps),
                          "policy": policy, "diag_sha256": diag_sha,
                          "body_fingerprint": info["body_fingerprint"],
                          "backend": "azureml", "hf_equivalent_flavor": "a100-large"})

    # The spec must sit NEXT TO the snapshot, because `code:` is relative to the spec file.
    spec_path = root / "scripts" / f"_azure_job_{arm}_{task}_{seed}.yaml"
    env_path = root / "scripts" / f"_azure_env_{env_name}.yaml"
    assert spec_path.parent == Path(info["dir"]).parent, \
        "job spec and snapshot must be siblings or the relative `code:` path will not resolve"
    _write_yaml(spec_path, spec)
    _write_yaml(env_path, env)
    print(f"  job spec      {spec_path}")
    print(f"  env spec      {env_path}")
    print("                Both are `az ml ... create -f` inputs, so this port is usable with")
    print("                NO Python SDK installed. That is deliberate: azure-ai-ml is not a")
    print("                dependency of anything that builds or prices a job.")

    # A spec carrying an unfilled <PLACEHOLDER> will be rejected by Azure at submit time with a
    # schema error that does not name the field. Say so here instead, while it is cheap.
    holes = sorted(set(re.findall(r"<[A-Za-z][A-Za-z0-9_.:/-]*>", _yaml(spec))))
    if holes:
        print(f"  NOT YET SUBMITTABLE   the job spec still contains {len(holes)} placeholder(s): "
              f"{', '.join(holes)}")
        print("                Fill them in, or re-run with --hf-token=none (correct for the")
        print("                public Qwen2.5 checkpoints this project uses) to emit a spec that")
        print("                is submittable as-is.")

    h = cost.get("hours", 0.0)
    print("")
    print(f"  cost this run {h:.2f} GPU-h -> "
          f"HF ${h * RATES['hf_a100_large']:.2f} | "
          f"Azure on-demand ${h * RATES['azure_ondemand']:.2f} | "
          f"Azure low-pri ${h * RATES['azure_lowpri']:.2f} | "
          f"Azure SPOT ${h * RATES['azure_spot']:.2f}")
    print(f"  timeout       {timeout_h} h  ({timeout_h * 3600} s in limits.timeout)")

    print_preconditions(workspace, resource_group, cluster, region, spot)

    print("\n  COLLECT AFTERWARDS (artifact first, log fallback):")
    print(f"    python scripts/azureml_backend.py --fetch=<job_name> "
          f"-g {resource_group} -w {workspace}")
    print(f"    python scripts/launch_prime_probe.py {arm} {seed} {steps} {task} "
          f"<lr> --collect=<downloaded std_log.txt>   # only if ./outputs is missing")

    if not submit:
        print("\n  DRY RUN -- nothing submitted, nothing created, nothing spent.")
        print("  Re-run with --submit to launch (requires quota, a workspace and a cluster).")
        print(bar)
        return 0

    return submit_job(spec_path=spec_path, env_path=env_path, workspace=workspace,
                      resource_group=resource_group, cluster=cluster, spot=spot)


def submit_job(*, spec_path: Path, env_path: Path, workspace: str, resource_group: str,
               cluster: str, spot: bool) -> int:
    """The only function here that can spend. Resolves resources by name; creates none.

    Mirrors the HF path's discipline exactly: `from huggingface_hub import run_uv_job` is
    imported at the bottom of launch_prime_probe.py, on the spend path only, so a machine that
    cannot spend can still build. Same here -- azure.ai.ml is imported HERE and nowhere else.
    """
    try:
        from azure.ai.ml import MLClient, load_job, load_environment      # noqa: F401
        from azure.identity import DefaultAzureCredential
    except ImportError:
        raise SystemExit(
            "azureml_backend: --submit on the Azure backend needs the v2 SDK, which is NOT a\n"
            "dependency of this project and is deliberately absent from the build path:\n"
            "    uv pip install -e \".[azure]\"      (azure-ai-ml, azure-identity)\n"
            "Everything except submission -- snapshot, entry transform, specs, cost, quota --\n"
            "works without it, which is why the dry run is a real check and not a stub.\n"
            "Alternatively submit the emitted YAML with no SDK at all:\n"
            f"    az ml environment create -f {env_path} -g {resource_group} -w {workspace}\n"
            f"    az ml job create        -f {spec_path} -g {resource_group} -w {workspace}")

    sub = os.environ.get("AZURE_SUBSCRIPTION_ID")
    if not sub:
        raise SystemExit("azureml_backend: set AZURE_SUBSCRIPTION_ID before --submit.")
    ml = MLClient(DefaultAzureCredential(), sub, resource_group, workspace)

    try:
        comp = ml.compute.get(cluster)
    except Exception as ex:
        raise SystemExit(
            f"azureml_backend: compute cluster {cluster!r} does not exist in {workspace!r}.\n"
            f"This tool does NOT create it -- an AmlCompute cluster bills. Create it yourself:\n"
            f"  az ml compute create -n {cluster} -g {resource_group} -w {workspace} \\\n"
            f"      --type AmlCompute --size {DEFAULT_SKU} "
            f"--tier {'low_priority' if spot else 'dedicated'} \\\n"
            f"      --min-instances 0 --max-instances 1\n({ex})")

    tier = str(getattr(comp, "tier", "") or "").lower().replace("-", "_")
    if spot and tier != "low_priority":
        raise SystemExit(
            f"azureml_backend: --spot was requested but cluster {cluster!r} resolved with "
            f"tier={tier!r}. Submitting anyway would silently bill "
            f"${RATES['azure_ondemand']:.3f}/GPU-h instead of ${RATES['azure_spot']:.3f} -- a "
            f"5.4x overspend that nothing downstream would catch. Refusing. Point --cluster at "
            f"a low_priority cluster, or drop --spot to accept dedicated pricing knowingly.")
    if not spot and tier == "low_priority":
        print(f"  NOTE cluster {cluster!r} is low_priority; this job CAN be evicted. Good "
              f"(cheap), but the run must tolerate it.")

    env_obj = load_environment(source=str(env_path))
    ml.environments.create_or_update(env_obj)
    job = load_job(source=str(spec_path))

    # --hf-token=env: substitute the real token into the IN-MEMORY job only. The YAML on disk
    # keeps the placeholder, so the token is never written to a file that could be committed.
    ev = getattr(job, "environment_variables", None) or {}
    if ev.get("HF_TOKEN") == HF_TOKEN_PLACEHOLDER:
        tok = os.environ.get("HF_TOKEN")
        if not tok:
            raise SystemExit(
                "azureml_backend: --hf-token=env was selected but HF_TOKEN is not set in this\n"
                "shell, so the job would run with the literal placeholder string. Either export\n"
                "HF_TOKEN, or use --hf-token=none (correct for public Qwen2.5 weights) or\n"
                "--hf-token=keyvault.")
        ev["HF_TOKEN"] = tok
        job.environment_variables = ev
        print("  HF_TOKEN injected into the submitted job from the local environment. It is NOT")
        print("  in the on-disk YAML, but it IS recorded in the workspace run definition and is")
        print("  readable by anyone with Reader on the workspace. Use a read-scoped token.")

    ret = ml.jobs.create_or_update(job)
    print("AZURE_JOB_NAME:", ret.name)
    print("AZURE_JOB_URL:", getattr(ret, "studio_url", "<see portal>"))
    print(f"  stream:  az ml job stream -n {ret.name} -g {resource_group} -w {workspace}")
    print(f"  fetch:   python scripts/azureml_backend.py --fetch={ret.name} "
          f"-g {resource_group} -w {workspace}")
    return 0


# ============================================================================================
# 9. COLLECT -- artifact retrieval, replacing the stdout scrape (which stays as the fallback).
# ============================================================================================
def fetch(job_name: str, resource_group: str, workspace: str, outdir: Path) -> Path:
    """Download a finished job's ./outputs and its logs.

    HF Jobs uploads no artifacts, which is the entire reason launch_prime_probe.collect() parses
    stdout. Azure ML DOES upload ./outputs, so the happy path here is a real JSON file and no
    parsing at all. The log path is kept because it is the only thing that survives a spot
    eviction: a job killed at step 90 wrote no ./outputs but did print 90 PRIME lines, and
    collect() rebuilds a partial result from exactly those through the same build_result_blob.
    """
    try:
        from azure.ai.ml import MLClient
        from azure.identity import DefaultAzureCredential
    except ImportError:
        raise SystemExit("azureml_backend --fetch needs the SDK: uv pip install -e \".[azure]\"\n"
                         "or, with no SDK:\n"
                         f"  az ml job download -n {job_name} -g {resource_group} "
                         f"-w {workspace} --all --download-path {outdir}")
    sub = os.environ.get("AZURE_SUBSCRIPTION_ID")
    if not sub:
        raise SystemExit("azureml_backend: set AZURE_SUBSCRIPTION_ID before --fetch.")
    ml = MLClient(DefaultAzureCredential(), sub, resource_group, workspace)
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    ml.jobs.download(name=job_name, download_path=str(outdir), all=True)

    art = next(iter(outdir.rglob("prime_result.json")), None)
    if art:
        print(f"  ARTIFACT   {art}   <- complete run; no stdout parsing needed")
        return art
    log = next(iter(outdir.rglob("std_log*.txt")), None)
    if log:
        print(f"  NO ./outputs -- the run did not reach PRIME_RESULT (spot eviction, timeout or")
        print(f"  a crash). Falling back to the log, which is what --collect was built for:")
        print(f"    python scripts/launch_prime_probe.py <arm> <seed> <steps> <task> <lr> "
              f"--collect={log}")
        return log
    raise SystemExit(f"azureml_backend: neither prime_result.json nor std_log*.txt under {outdir}")


# ============================================================================================
# 10. YAML emitter. Deliberately dependency-free -- PyYAML is not a build dependency of the
#     Azure path and adding one to emit two files would be silly.
# ============================================================================================
def _write_yaml(path: Path, obj: dict) -> None:
    path.write_text(_yaml(obj) + "\n", encoding="utf-8")


def _yaml(obj, indent=0) -> str:
    sp = "  " * indent
    if isinstance(obj, dict):
        out = []
        for k, v in obj.items():
            if isinstance(v, (dict, list)) and v:
                out.append(f"{sp}{k}:")
                out.append(_yaml(v, indent + 1))
            elif isinstance(v, (dict, list)):
                out.append(f"{sp}{k}: {'{}' if isinstance(v, dict) else '[]'}")
            else:
                out.append(f"{sp}{k}: {_scalar(v)}")
        return "\n".join(out)
    if isinstance(obj, list):
        out = []
        for v in obj:
            if isinstance(v, dict):
                body = _yaml(v, indent + 1)
                out.append(f"{sp}-\n{body}")
            else:
                out.append(f"{sp}- {_scalar(v)}")
        return "\n".join(out)
    return f"{sp}{_scalar(obj)}"


def _scalar(v) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if v is None:
        return "null"
    s = str(v)
    if s == "" or any(c in s for c in ":#{}[],&*?|<>=!%@`'\"\\") or s.strip() != s:
        return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'
    return s


# ============================================================================================
# 11. STANDALONE ENTRY -- quota / cost / quota-request / fetch, none of which need the launcher.
# ============================================================================================
def _main(argv):
    import argparse
    p = argparse.ArgumentParser(
        prog="azureml_backend",
        description="Azure ML backend for the PRIME probe. Read-only unless --fetch is used; "
                    "creates nothing and submits nothing from this entry point.")
    p.add_argument("--quota", action="store_true", help="read-only quota report")
    p.add_argument("--quota-request", action="store_true", help="print the request to file")
    p.add_argument("--cost", action="store_true", help="print the cost table")
    p.add_argument("--selftest", action="store_true", help="offline transform/spec checks")
    p.add_argument("--fetch", metavar="JOB_NAME", default=None)
    p.add_argument("-g", "--resource-group", default="fr-prime-rg")
    p.add_argument("-w", "--workspace", default="fr-prime-ws")
    p.add_argument("--out", default=None)
    a = p.parse_args(argv)

    did = False
    if a.quota:
        print_quota_report()
        did = True
    if a.quota_request:
        print_quota_request()
        did = True
    if a.cost:
        cost_table()
        did = True
    if a.selftest:
        _selftest()
        did = True
    if a.fetch:
        root = Path(__file__).resolve().parents[1]
        fetch(a.fetch, a.resource_group, a.workspace,
              Path(a.out or (root / "runs" / "prime" / f"azure_{a.fetch}")))
        did = True
    if not did:
        p.print_help()
    return 0


def _selftest():
    """Offline. No Azure, no SDK, no network, no spend. Checks the things that can silently
    ship a broken job: the transform, the same-body guarantee, and the YAML."""
    bar = "=" * 94
    print("\n" + bar)
    print("AZURE BACKEND SELFTEST (offline; builds nothing on Azure, spends nothing)")
    print(bar)
    root = Path(__file__).resolve().parents[1]

    sys.path.insert(0, str(root))
    fake_hf = '''# /// script
# dependencies = ["torch>=2.6","transformers>=4.47"]
# [[tool.uv.index]]
# name = "pytorch-cu128"
# url = "https://download.pytorch.org/whl/cu128"
# explicit = true
# [tool.uv.sources]
# torch = [{ index = "pytorch-cu128" }]
# ///
import base64, hashlib, io, json, sys, tarfile
_PKG_B64 = "AAAA"
tarfile.open(fileobj=io.BytesIO(base64.b64decode(_PKG_B64)), mode="r:gz").extractall("/tmp/fr")
sys.path.insert(0, "/tmp/fr")

_raw = open("/tmp/fr/prime_diag.json", "rb").read()
X = hashlib.sha256(_raw).hexdigest()
open("/tmp/prime_result.json", "w").write(json.dumps({"x": X}))
print("PRIME_RESULT done")
'''
    az = to_entry_script(fake_hf)
    assert "_PKG_B64" not in az, "b64 survived the transform"
    assert "tarfile" not in az, "tarball extraction survived the transform"
    assert "/// script" not in az, "PEP 723 header survived the transform"
    assert "/tmp/fr" not in az, "/tmp/fr survived the transform"
    assert "/tmp/prime_result.json" not in az, "/tmp result path survived the transform"
    assert 'os.path.join(_HERE, "prime_diag.json")' in az, "diag path not rewritten"
    assert '"outputs/prime_result.json"' in az, "result path not rewritten"
    compile(az, "<entry>", "exec")
    print("  OK  transform: header, b64, tarball and both /tmp paths all removed; compiles")

    fp_hf, fp_az = body_fingerprint(fake_hf), body_fingerprint(az)
    assert fp_hf == fp_az, f"same-body guarantee is broken: {fp_hf[:16]} != {fp_az[:16]}"
    print(f"  OK  same-body fingerprint matches ({fp_hf[:16]}...)")

    tampered = az.replace('print("PRIME_RESULT done")', 'print("PRIME_RESULT tampered")')
    try:
        assert_same_body(fake_hf, tampered)
    except SystemExit:
        print("  OK  a one-line change to the job body FAILS the same-body guard (as it must)")
    else:
        raise AssertionError("same-body guard did not catch a tampered body")

    deps = pep723_deps(fake_hf)
    assert deps == ["torch>=2.6", "transformers>=4.47"], deps
    assert pep723_torch_index(fake_hf) == "https://download.pytorch.org/whl/cu128"
    print(f"  OK  PEP 723 parse: deps={deps} index=cu128 (single source of truth preserved)")

    for bad, why in ((fake_hf.replace("# /// script", "# nope"), "missing PEP 723 header"),
                     (fake_hf.replace('_PKG_B64 = "AAAA"', "_PKG = 1"), "missing b64 line")):
        try:
            to_entry_script(bad)
        except SystemExit:
            pass
        else:
            raise AssertionError(f"transform accepted a script with a {why}")
    print("  OK  a drifted delivery preamble is REJECTED, not silently patched around")

    spec = job_spec(source_dir=Path("snap"), entry_rel="entry.py", exp_name="e",
                    display_name="d", compute="c", environment="azureml:x@latest",
                    timeout_h=3, spot=True, hf_token_mode="keyvault", kv_uri=None,
                    tags={"a": "b"})
    y = _yaml(spec)
    assert "limits:" in y and "timeout: 10800" in y, y
    assert "expected_tier: low_priority" in y
    assert not re.search(r"(?m)^\s*HF_TOKEN:", y), \
        "keyvault mode must not emit an HF_TOKEN env var at all"
    assert "FR_HFTOKEN_VAULT_URI" in y, "keyvault mode must name the vault it will read"

    yenv = _yaml(job_spec(source_dir=Path("snap"), entry_rel="entry.py", exp_name="e",
                          display_name="d", compute="c", environment="azureml:x@latest",
                          timeout_h=3, spot=False, hf_token_mode="env", kv_uri=None, tags={}))
    assert re.search(r"(?m)^\s*HF_TOKEN:", yenv), "env mode must declare the variable"
    assert HF_TOKEN_PLACEHOLDER in yenv, "env mode must write a PLACEHOLDER, never a token"
    assert "${{" not in yenv, "GitHub-Actions secret templating is not valid Azure ML v2"
    ynone = _yaml(job_spec(source_dir=Path("snap"), entry_rel="entry.py", exp_name="e",
                           display_name="d", compute="c", environment="azureml:x@latest",
                           timeout_h=3, spot=False, hf_token_mode="none", kv_uri=None, tags={}))
    assert not re.search(r"(?m)^\s*HF_TOKEN:", ynone) and "FR_HFTOKEN" not in ynone

    env = environment_spec(deps, "https://download.pytorch.org/whl/cu128", "e2", None)
    ey = _yaml(env)
    assert "extra-index-url" in ey and BASE_IMAGE in ey
    print("  OK  job + environment YAML emit; timeout in seconds; all three token modes")
    print("      behave (keyvault: no var; env: placeholder only, no real token on disk;")
    print("      none: nothing at all)")

    h = 14.04
    assert abs(h * RATES["azure_spot"] - 9.53) < 0.05
    assert abs(h * RATES["hf_a100_large"] - 35.10) < 0.05
    print(f"  OK  cost arithmetic: 14.04 GPU-h = ${h * RATES['hf_a100_large']:.2f} HF vs "
          f"${h * RATES['azure_spot']:.2f} Azure spot")

    q = quota_report(["eastus"])
    print(f"  OK  quota probe is read-only and reports: "
          f"{q.get('blocked') or 'readable'}")
    print("\nSELFTEST PASS  (nothing submitted, nothing created, nothing spent)")
    print(bar)


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv[1:]))
